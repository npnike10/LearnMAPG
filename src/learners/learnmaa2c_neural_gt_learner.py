"""On-policy neural learnability; see docs/LEARNMAA2C_NEURAL_EXPECTATIONS.md."""
from pathlib import Path
import copy
import time
import numpy as np
import torch as th
from .actor_critic_learner import ActorCriticLearner
from utils.neural_learnability import build_potential, DeltaModel, TransitionReplay, action_moments
from utils.neural_reward_oracles import ContextRewardOracle
from utils.reward_oracles import build_reward_oracle
from utils.reward_oracle_executor import RewardOracleExecutor

class LearnMAA2CNeuralGTLearner(ActorCriticLearner):

    def __init__(self, mac, scheme, logger, args):
        if args.potential_expectation_mode not in ('exact', 'sampled'):
            raise ValueError('Unknown expectation mode')
        self.exact = args.potential_expectation_mode == 'exact'
        requirements = dict(common_reward=True, obs_last_action=False, standardise_rewards=False, standardise_returns=False, mac='basic_mac', agent_output_type='pi_logits', mask_before_softmax=True, action_selector='soft_policies', critic_type='cv_critic', add_value_last_step=True, pg_diagnostics_enabled=False)
        if self.exact:
            requirements['use_rnn'] = False
        for key, value in requirements.items():
            if getattr(args, key, None) != value:
                raise ValueError(f'Neural GT requires {key}={value}')
        if not args.buffer_size == args.batch_size == args.batch_size_run:
            raise ValueError('Neural GT requires buffer_size == batch_size == batch_size_run')
        if not 0 <= args.gamma < 1:
            raise ValueError('gamma must be in [0,1)')
        self.potential_architecture = getattr(args, 'potential_architecture', 'shared')
        self.feature_gep = self.potential_architecture in ('raw_state', 'predictive_encoder')
        positive = ('potential_state_batch_size', 'potential_other_action_pairs', 'potential_query_chunk_size',
                    'transition_buffer_size', 'transition_batch_size', 'transition_update_interval')
        if not self.feature_gep:
            positive += ('potential_bound', 'potential_ratio_epsilon', 'potential_update_steps')
        for key in positive:
            if getattr(args, key) <= 0:
                raise ValueError(f'{key} must be positive')
        if args.transition_warmup_steps < 0:
            raise ValueError('Warmup must be nonnegative')
        super().__init__(mac, scheme, logger, args)
        d = int(np.prod(scheme['state']['vshape']))
        if self.feature_gep:
            cap = getattr(args, "gep_shaping_rms_cap", 0.)
            if not np.isfinite(cap) or cap < 0:
                raise ValueError("gep_shaping_rms_cap must be finite and nonnegative")
            from utils.feature_gep import LinearPotential
            if self.exact or not np.isfinite(args.gep_eps) or args.gep_eps <= 0 or args.feature_dim < 1:
                raise ValueError('Feature GEP requires sampled mode, positive dimension and finite positive ridge')
            self.potential = LinearPotential(d, args.n_agents, args.n_actions, self.potential_architecture, args.feature_dim)
        else:
            self.potential = build_potential(d, args.n_agents, args.potential_bound, args.potential_hidden_dim, self.potential_architecture)
        self.transition_model = DeltaModel(d, args.n_agents, args.n_actions, args.transition_hidden_dim)
        self.potential_optimizer = (None if self.potential_architecture == "raw_state" else th.optim.Adam(self.potential.parameters(), lr=args.potential_lr))
        self.transition_optimizer = th.optim.Adam(self.transition_model.parameters(), lr=args.transition_lr)
        self.transition_replay = TransitionReplay(args.transition_buffer_size)
        self.spec = getattr(args, 'reward_oracle_spec', None)
        if self.spec is None and args.ground_truth_reward_oracle != 'stage_gate_mmdp':
            raise ValueError('This environment needs a validated reward context and termination provider')
        self.reward_oracle = ContextRewardOracle(args) if self.spec else build_reward_oracle(args.ground_truth_reward_oracle, args)
        self.reward_oracle_executor = RewardOracleExecutor(
            self.reward_oracle, getattr(args, 'reward_oracle_workers', 0),
            getattr(args, 'reward_oracle_chunk_size', 1024))
        self.solver = None
        if self.exact:
            if args.ground_truth_reward_oracle != 'stage_gate_mmdp' or args.transition_warmup_steps:
                raise ValueError('Exact neural mode requires StageGate and zero warmup')
            from utils.dynamics_adapters import build_dynamics_adapter
            from utils.learnability_pbrs import LearnabilityPotentialSolver
            self.adapter = build_dynamics_adapter('stage_gate_mmdp', args)
            self.solver = LearnabilityPotentialSolver(self.adapter, self.reward_oracle, args.gamma)
        self.transition_updates = 0
        self.potential_updates = 0
        self.main_updates = 0
        self.last_t_env = 0

    def _log(self, name, value):
        self.logger.log_stat(name, float(value.detach() if isinstance(value, th.Tensor) else value), self.last_t_env)

    def _terminal(self, states, actions, rewards, steps, cumulative):
        if not self.spec:
            stage = states[:, :self.n_agents + 1].argmax(-1)
            return (stage == self.n_agents - 1) & (actions[:, self.n_agents - 1] == self.n_agents - 1)
        limit = min(self.args.episode_limit, self.args.reward_oracle_limit or self.args.episode_limit)
        done = steps + 1 >= limit
        if self.spec['kind'] == 'lbf':
            scale = self.n_agents if self.args.reward_scalarisation == 'mean' else 1
            done = done | ((cumulative + rewards) * scale >= 1 - 1e-06)
        return done

    def _transition_updates(self, batch, valid, warmup):
        mask = valid & ~batch['terminated'][:, :-1, 0].bool()
        s = batch['state'][:, :-1][mask]
        a = batch['actions'][:, :-1][mask].squeeze(-1)
        sn = batch['state'][:, 1:][mask]
        if len(s):
            with th.no_grad():
                delta = sn - s
                err = self.transition_model(s, a) - delta
                self._log('transition_online_mse_error', err.square().sum(-1).mean())
                self._log('transition_online_relative_l2_error', (err.norm(dim=-1) / (delta.norm(dim=-1) + 1e-08)).mean())
                self._log('transition_zero_delta_fraction', (delta.norm(dim=-1) == 0).float().mean())
            self.transition_replay.append(s, a, sn)
        count = self.args.transition_warmup_update_steps if warmup else self.args.transition_update_steps
        if not warmup and self.main_updates % self.args.transition_update_interval:
            count = 0
        losses = []
        for _ in range(count if self.transition_replay.size else 0):
            s, a, sn = self.transition_replay.sample(self.args.transition_batch_size, batch.device)
            loss = (self.transition_model(s, a) - (sn - s)).square().sum(-1).mean()
            self.transition_optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.transition_model.parameters(), 10.0, error_if_nonfinite=True)
            self.transition_optimizer.step()
            if self.potential_architecture == 'predictive_encoder':
                actions = th.nn.functional.one_hot(a.long(), self.n_actions).flatten(-2).to(s)
                error = self.potential.predictor(s, actions) - (sn - s)
                self.potential_optimizer.zero_grad()
                error.square().sum(-1).mean().backward()
                th.nn.utils.clip_grad_norm_(self.potential.parameters(), 10., error_if_nonfinite=True)
                self.potential_optimizer.step()
            self.transition_updates += 1
            losses.append(loss.item())
        if losses:
            self._log('transition_train_mse_loss', np.mean(losses))
        self._log('transition_replay_size', self.transition_replay.size)
        self._log('transition_optimizer_updates', self.transition_updates)

    def _sampled_chunks(self, batch, valid, policy):
        ids = valid.nonzero()
        q = len(ids)
        stratified = self.feature_gep and getattr(self.args, 'gep_reward_stratified', False)
        if stratified:
            from utils.feature_gep import stratified_timesteps
            rewarded = batch['reward'][ids[:, 0], ids[:, 1], 0] != 0
            ids, inverse = stratified_timesteps(ids, rewarded, self.args.potential_state_batch_size)
        else:
            ids = ids[th.randperm(q, device=ids.device)[:self.args.potential_state_batch_size]]
        e, t = ids.unbind(-1)
        b = len(e)
        k = self.args.potential_other_action_pairs
        probs = policy[e, t].detach()
        draws = th.distributions.Categorical(probs).sample((k, 2)).permute(2, 0, 1, 3)
        cumulative = batch['reward'][:, :-1, 0].cumsum(1) - batch['reward'][:, :-1, 0]
        weight = q * (1 - self.args.gamma) / (batch.batch_size * b) * self.args.gamma ** t
        if stratified:
            weight = inverse * (1 - self.args.gamma) / batch.batch_size * self.args.gamma ** t
        for row in range(b):
            for agent in range(self.n_agents):
                available = batch['avail_actions'][e[row], t[row], agent].nonzero().flatten()
                a = draws[row].unsqueeze(2).expand(k, 2, len(available), self.n_agents).clone()
                a[..., agent] = available
                yield (batch['state'][e[row], t[row]], a, agent, probs[row, agent, available], weight[row], t[row], cumulative[e[row], t[row]], batch['reward_oracle_context'][e[row], t[row]] if self.spec else None)

    def _query_chunks(self, groups):
        chunk, count = ([], 0)
        for group in groups:
            queries = group[1].numel() // self.n_agents
            if chunk and count + queries > self.args.potential_query_chunk_size:
                yield chunk
                chunk, count = ([], 0)
            chunk.append(group)
            count += queries
        if chunk:
            yield chunk

    @th.no_grad()
    def _prepare_potential_queries(self, chunks):
        """Cache fixed query outputs for one optimizer step, preserving row order."""
        rows = []
        for groups in chunks:
            states, actions, identities, steps, totals, contexts = ([], [], [], [], [], [])
            for state, a, agent, p, w, step, total, context in groups:
                a = a.reshape(-1, self.n_agents)
                states.append(state.expand(len(a), -1))
                actions.append(a)
                identities.append(th.full((len(a),), agent, device=state.device))
                steps.append(step.expand(len(a)))
                totals.append(total.expand(len(a)))
                if context is not None:
                    contexts.append(context.expand(len(a), -1))
            rows.append((th.cat(states), th.cat(actions), th.cat(identities),
                         th.cat(steps), th.cat(totals), th.cat(contexts) if contexts else None))

        states = th.cat([row[0] for row in rows])
        actions = th.cat([row[1] for row in rows])
        contexts = th.cat([row[5] for row in rows]) if rows[0][5] is not None else None
        # Include reward-only context: identical observations need not imply
        # identical physical states. Agent identity/history is retained below.
        arrays = [x.detach().cpu().numpy() for x in (states, actions)]
        if contexts is not None:
            arrays.append(contexts.detach().cpu().numpy())
        seen, first, inverse = ({}, [], [])
        for index in range(len(states)):
            key = tuple(array[index].tobytes() for array in arrays)
            if key not in seen:
                seen[key] = len(first)
                first.append(index)
            inverse.append(seen[key])
        # Deduplication already copied rows to CPU. Reuse those copies for
        # CPU workers instead of sending repeated GPU contexts back again.
        executor = self.reward_oracle_executor
        parallel_rewards = None
        if executor.workers:
            cpu_rows = [th.from_numpy(array[first]) for array in arrays]
            begin = time.perf_counter()
            parallel_rewards = executor.evaluate(*cpu_rows).to(states)
            self.oracle_seconds += time.perf_counter() - begin
        first = th.tensor(first, device=states.device)
        inverse = th.tensor(inverse, device=states.device)
        rewards, following = ([], [])
        for indices in first.split(self.args.potential_query_chunk_size):
            state, action = states[indices], actions[indices]
            if parallel_rewards is None:
                begin = time.perf_counter()
                reward = executor.evaluate(state, action, contexts[indices] if contexts is not None else None)
                self.oracle_seconds += time.perf_counter() - begin
                rewards.append(reward)
            following.append(self.transition_model.predict_next_state(state, action)[:, 0])
        self.unique_query_count = getattr(self, 'unique_query_count', 0) + len(first)
        reward = (parallel_rewards if parallel_rewards is not None else th.cat(rewards))[inverse]
        following = th.cat(following)[inverse]
        prepared, offset = ([], 0)
        for state, action, identity, step, total, _ in rows:
            end = offset + len(state)
            # Termination can depend on timestep/episode return even when a
            # reward and successor query is shared between histories.
            done = self._terminal(state, action, reward[offset:end], step, total)
            prepared.append((reward[offset:end], done, following[offset:end], identity))
            offset = end
        return prepared

    def _chunk_moments(self, groups, prepared=None):
        if prepared is None:
            prepared = self._prepare_potential_queries([groups])[0]
        reward, done, following, identities = prepared
        values = reward + self.args.gamma * ~done * self.potential(following, identities)
        self.query_count += len(values)
        # Each bucket has the same [pairs, 2, available actions] shape.
        # Batch only the moment arithmetic, leaving potential evaluation and
        # the final agent reduction in their original order.
        buckets, agents = ({}, [])
        offset = 0
        for index, group in enumerate(groups):
            shape = tuple(group[1].shape[:-1])
            buckets.setdefault(shape, []).append((index, offset, group[3], group[4]))
            offset += int(np.prod(shape))
            agents.append(group[2])
        signals = values.new_zeros(len(groups))
        noises = values.new_zeros(len(groups))
        for shape, entries in buckets.items():
            indices = th.tensor([entry[0] for entry in entries], device=values.device)
            starts = th.tensor([entry[1] for entry in entries], device=values.device)
            rows = starts[:, None] + th.arange(int(np.prod(shape)), device=values.device)
            probabilities = th.stack([entry[2] for entry in entries])
            weights = th.stack([entry[3] for entry in entries])
            signal, noise = action_moments(values[rows].reshape(len(entries), *shape), probabilities)
            signals = signals.index_copy(0, indices, signal * weights)
            noises = noises.index_copy(0, indices, noise * weights)
        index = th.tensor(agents, device=values.device)
        signal = values.new_zeros(self.n_agents).index_add(0, index, signals)
        noise = values.new_zeros(self.n_agents).index_add(0, index, noises)
        return (signal, noise)

    def _update_potential(self, batch, valid, policy):
        if self.feature_gep:
            from utils.feature_gep import fit_feature_gep
            return fit_feature_gep(self, batch, valid, policy)
        self.oracle_seconds, self.query_count = (0.0, 0)
        self.unique_query_count = 0
        for _ in range(self.args.potential_update_steps):
            self.potential_optimizer.zero_grad()
            if self.exact:
                from utils.tabular_evaluation import tabular_policy
                with th.no_grad():
                    matrices = self.solver.compute_matrices(tabular_policy(self.mac, self.adapter).cpu().numpy())
                states = th.as_tensor(self.adapter.get_policy_inputs()['state'][self.adapter.get_non_terminal_states()], device=batch.device)
                phi = self.potential.all_agents(states).T.double()
                x = th.cat((phi, phi.new_ones((self.n_agents, 1))), -1)
                A = th.as_tensor(matrices.numerator, device=batch.device)
                B = th.as_tensor(matrices.denominator, device=batch.device)
                signal = th.einsum('ni,nij,nj->n', x, A, x)
                noise = th.einsum('ni,nij,nj->n', x, B, x)
                loss = -(signal / (noise + self.args.potential_ratio_epsilon)).mean()
                loss.backward()
            else:
                chunks = list(self._query_chunks(self._sampled_chunks(batch, valid, policy)))
                prepared = self._prepare_potential_queries(chunks)
                signal = th.zeros(self.n_agents, device=batch.device)
                noise = signal.clone()
                with th.no_grad():
                    for chunk, cached in zip(chunks, prepared):
                        s, n = self._chunk_moments(chunk, cached)
                        signal += s
                        noise += n
                alpha = 1 / (noise + self.args.potential_ratio_epsilon)
                beta = -signal * alpha.square()
                for chunk, cached in zip(chunks, prepared):
                    s, n = self._chunk_moments(chunk, cached)
                    (-(alpha * s + beta * n).mean()).backward()
            if self.potential_architecture == 'independent':
                agent_norms = self.potential.clip_grad_norm_(10.0)
                norm = agent_norms.norm()
            else:
                norm = th.nn.utils.clip_grad_norm_(self.potential.parameters(), 10.0, error_if_nonfinite=True)
            self.potential_optimizer.step()
            self.potential_updates += 1
        for i in range(self.n_agents):
            self._log(f'potential_signal_agent_{i}', signal[i])
            self._log(f'potential_noise_agent_{i}', noise[i])
            self._log(f'potential_ratio_agent_{i}', signal[i] / (noise[i] + self.args.potential_ratio_epsilon))
        if self.potential_architecture == 'independent':
            for i in range(self.n_agents):
                self._log(f'potential_grad_norm_agent_{i}', agent_norms[i])
                self._log(f'potential_clipped_grad_norm_agent_{i}', agent_norms[i] * (10.0 / (agent_norms[i] + 1e-6)).clamp(max=1))
        self._log('potential_grad_norm', norm)
        self._log('potential_optimizer_updates', self.potential_updates)
        self._log('reward_oracle_seconds', self.oracle_seconds)
        self._log('counterfactual_evaluations', self.query_count)
        self._log('counterfactual_unique_queries', self.unique_query_count)

    @th.no_grad()
    def _rollout_policy_probabilities(self, batch):
        """Replay complete episodes before sampling timesteps; preserve live MAC memory."""
        previous_hidden = self.mac.hidden_states
        try:
            self.mac.init_hidden(batch.batch_size)
            return th.stack([
                self.mac.forward(batch, t=t)
                for t in range(batch.max_seq_length - 1)
            ], dim=1)
        finally:
            self.mac.hidden_states = previous_hidden

    def train(self, batch, t_env, episode_num):
        self.last_t_env = t_env
        valid = batch['filled'][:, :-1, 0].bool() & batch['filled'][:, 1:, 0].bool()
        valid &= ~th.cat((th.zeros_like(valid[:, :1]), batch['terminated'][:, :-2, 0].bool()), 1)
        if not valid.any():
            return
        warmup = bool(batch['warmup_transition'][:, :-1, 0][valid].any())
        before = None
        if self.feature_gep and not warmup:
            with th.no_grad():
                before = self.potential.all_agents(batch['state'][:, :-1][valid])
        begin = time.perf_counter()
        if not self.exact:
            self._transition_updates(batch, valid, warmup)
        self._log('transition_update_seconds', time.perf_counter() - begin)
        self._log('transition_warmup_active', warmup)
        if warmup:
            return
        policy = self._rollout_policy_probabilities(batch)
        if before is None:
            with th.no_grad():
                before = self.potential.all_agents(batch['state'][:, :-1][valid])
        begin = time.perf_counter()
        self._update_potential(batch, valid, policy)
        self._log('potential_update_seconds', time.perf_counter() - begin)
        with th.no_grad():
            phi = self.potential.all_agents(batch['state'])
            rewards = batch['reward'][:, :-1] + self.args.gamma * (1 - batch['terminated'][:, :-1].float()) * phi[:, 1:] - phi[:, :-1]
            rewards *= valid.unsqueeze(-1)
            current = phi[:, :-1][valid]
            self._log('potential_abs_max', current.abs().max())
            if not self.feature_gep:
                self._log('potential_saturation_fraction', (current.abs() > 0.95 * self.args.potential_bound).float().mean())
            self._log('potential_drift', (current - before).square().mean().sqrt())
            shaping = (rewards - batch['reward'][:, :-1])[valid]
            shaping_rms = shaping.square().mean(0).sqrt()
            if self.feature_gep and not getattr(self.args, 'gep_apply_shaping', True):
                rewards = (batch['reward'][:, :-1] * valid.unsqueeze(-1)).expand_as(rewards)
                shaping_rms = th.zeros_like(shaping_rms)
            for i in range(self.n_agents):
                self._log(f'shaping_reward_rms_agent_{i}', shaping_rms[i])

        class ShapedBatch:

            def __init__(self, original, shaped):
                self.original, self.shaped = (original, shaped)

            def __getattr__(self, key):
                return getattr(self.original, key)

            def __getitem__(self, key):
                return self.shaped if key == 'reward' else self.original[key]
        shaped = th.cat((rewards, rewards.new_zeros((batch.batch_size, 1, self.n_agents))), 1)
        actor_begin = time.perf_counter()
        original_args = self.args
        self.args = copy.copy(original_args)
        self.args.common_reward = False
        try:
            super().train(ShapedBatch(batch, shaped), t_env, episode_num)
        finally:
            self.args = original_args
        self._log('actor_critic_update_seconds', time.perf_counter() - actor_begin)
        if th.device(batch.device).type == 'cuda':
            self._log('peak_cuda_memory_bytes', th.cuda.max_memory_allocated(batch.device))
        self.main_updates += 1

    def close(self):
        self.reward_oracle_executor.close()

    def cuda(self):
        super().cuda()
        self.potential.cuda()
        self.transition_model.cuda()

    def save_models(self, path):
        super().save_models(path)
        th.save(dict(potential_architecture=self.potential_architecture, potential=self.potential.state_dict(), transition=self.transition_model.state_dict(), potential_optimizer=self.potential_optimizer.state_dict() if self.potential_optimizer else None, transition_optimizer=self.transition_optimizer.state_dict(), replay=self.transition_replay.state_dict(), main_updates=self.main_updates, transition_updates=self.transition_updates, potential_updates=self.potential_updates, t_env=self.last_t_env, target_critic=self.target_critic.state_dict(), critic_steps=self.critic_training_steps, target_step=self.last_target_update_step, rng=th.get_rng_state(), cuda_rng=th.cuda.get_rng_state_all() if th.cuda.is_available() else []), Path(path) / 'neural_gt.th')

    def load_models(self, path):
        saved = th.load(Path(path) / 'neural_gt.th', map_location='cpu', weights_only=True)
        architecture = saved.get('potential_architecture', 'shared')
        if architecture != self.potential_architecture:
            raise ValueError(f'Potential architecture mismatch: checkpoint={architecture}, learner={self.potential_architecture}')
        super().load_models(path)
        self.potential.load_state_dict(saved['potential'])
        self.transition_model.load_state_dict(saved['transition'])
        if self.potential_optimizer:
            self.potential_optimizer.load_state_dict(saved['potential_optimizer'])
        self.transition_optimizer.load_state_dict(saved['transition_optimizer'])
        self.transition_replay.load_state_dict(saved['replay'])
        self.main_updates = saved['main_updates']
        self.transition_updates = saved['transition_updates']
        self.potential_updates = saved['potential_updates']
        self.last_t_env = self.restored_t_env = saved['t_env']
        self.target_critic.load_state_dict(saved['target_critic'])
        self.critic_training_steps = saved['critic_steps']
        self.last_target_update_step = saved['target_step']
        th.set_rng_state(saved['rng'])
        if th.cuda.is_available() and saved['cuda_rng']:
            th.cuda.set_rng_state_all(saved['cuda_rng'])
