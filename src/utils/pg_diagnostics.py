"""Frozen-gradient diagnostics and exact evaluation around real actor updates."""

import copy
import random
import time
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import torch as th

from components.episode_buffer import EpisodeBatch
from utils.dynamics_adapters import build_dynamics_adapter
from utils.reward_oracles import build_reward_oracle
from utils.rl_utils import build_masks
from utils.tabular_evaluation import evaluate_task, exact_task_gradient, gradient_vectors, tabular_policy


@contextmanager
def preserve_rng():
    """Even a user-supplied sampler must not consume the training RNG streams."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch_state = th.random.get_rng_state()
    cuda_state = th.cuda.get_rng_state_all() if th.cuda.is_initialized() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        th.random.set_rng_state(torch_state)
        if cuda_state is not None:
            th.cuda.set_rng_state_all(cuda_state)


def copy_mac(mac):
    # hidden_states can carry a non-leaf training graph, which deepcopy rejects.
    frozen = copy.copy(mac)
    frozen.agent = copy.deepcopy(mac.agent)
    frozen.hidden_states = None
    frozen.args = copy.deepcopy(mac.args)
    frozen.action_selector = copy.deepcopy(mac.action_selector)
    return frozen


def model_batch(adapter, oracle, spec, policy, batch_size, scheme, device, rng,
                *, truncation_as_termination=False):
    """Fresh on-policy episodes, including a filled final observation and raw rewards."""
    policy = np.asarray(policy, dtype=np.float64)
    policy = policy / policy.sum(axis=-1, keepdims=True)
    horizon = spec["collection_horizon"]
    states = adapter.get_non_terminal_states()
    positions = {state: i for i, state in enumerate(states)}
    inputs = adapter.get_policy_inputs()
    rows = adapter.get_effective_action_rows()
    full_p = adapter.get_transition_probabilities(rows.state_indices, rows.joint_actions)
    raw_rewards = oracle.evaluate(th.as_tensor(inputs["state"][rows.state_indices], dtype=th.float64),
                                  th.as_tensor(rows.joint_actions)).detach().cpu().numpy().reshape(-1)
    history = np.zeros((batch_size, horizon + 1), dtype=np.int64)
    actions = np.zeros((batch_size, horizon + 1, adapter.n_agents), dtype=np.int64)
    rewards = np.zeros((batch_size, horizon, 1))
    terminated = np.zeros((batch_size, horizon, 1), dtype=np.uint8)
    lengths = np.zeros(batch_size, dtype=np.int64)
    rho = adapter.get_initial_state_distribution().reshape(-1)
    for b in range(batch_size):
        state = int(rng.choice(states, p=rho))
        history[b, 0] = state
        for t in range(horizon):
            joint = np.array([rng.choice(adapter.n_actions, p=policy[positions[state], i])
                              for i in range(adapter.n_agents)])
            row = int(adapter.state_actions_to_row_indices(np.array(state), joint))
            following = int(rng.choice(adapter.get_num_states(), p=full_p[row]))
            if spec["reward_mode"] == "deterministic":
                reward = raw_rewards[row]
            else:
                sampled = np.asarray(adapter.sample_rewards(
                    np.array([state]), joint[None, :], np.array([following]), rng, oracle
                ))
                if sampled.shape not in {(1,), (1, 1)} or not np.isfinite(sampled).all():
                    raise ValueError("Reward sampler must return one finite scalar team reward per row.")
                reward = sampled.reshape(-1)[0]
            is_terminal = following == adapter.get_terminal_state()
            actions[b, t], rewards[b, t, 0] = joint, reward
            terminated[b, t, 0] = is_terminal or (truncation_as_termination and t + 1 == horizon)
            history[b, t + 1] = following
            lengths[b] = t + 1
            if is_terminal:
                break
            state = following
    max_length = int(lengths.max())
    scheme = {name: copy.deepcopy(value) for name, value in scheme.items() if name != "filled"}
    batch = EpisodeBatch(scheme, {"agents": adapter.n_agents}, batch_size, max_length + 1, device=device)
    filled = np.arange(max_length + 1)[None, :] <= lengths[:, None]
    for name, table in inputs.items():
        values = table[history[:, :max_length + 1]].copy()
        values[~filled] = 0
        batch.update({name: th.as_tensor(values, device=device)}, mark_filled=False)
    batch["filled"][:] = th.as_tensor(filled[..., None], device=device)
    batch["actions"][:] = th.as_tensor(actions[:, :max_length + 1, :, None], device=device)
    if "actions_onehot" in batch.scheme:
        batch["actions_onehot"][:] = th.nn.functional.one_hot(batch["actions"].squeeze(-1), adapter.n_actions)
    batch["reward"][:, :max_length] = th.as_tensor(rewards[:, :max_length], dtype=batch["reward"].dtype, device=device)
    batch["terminated"][:, :max_length] = th.as_tensor(terminated[:, :max_length], device=device)
    return batch


def frozen_estimator_gradients(snapshot, batch, return_stats_before, kind):
    """Same rewards, cached-critic estimator, masks and log stabilization as training."""
    mask, bootstrap_mask = build_masks(batch)
    agent_mask = mask.repeat(1, 1, snapshot.n_agents)
    snapshot.mac.init_hidden(batch.batch_size)
    pi = th.stack([snapshot.mac.forward(batch, t=t) for t in range(batch.max_seq_length - 1)], 1)
    with th.no_grad():
        rewards = batch["reward"][:, :-1]
        if kind == "LearnMAA2CGTLearner":
            rewards = snapshot._shaped_rewards(batch, mask)
        elif kind == "DRMAA2CGTLearner":
            counterfactual = snapshot._counterfactual_rewards(batch, batch["actions"][:, :-1], mask)
            if snapshot.args.standardise_rewards:
                counterfactual = (counterfactual - snapshot.rew_ms.mean) / th.sqrt(snapshot.rew_ms.var)
            policy = pi.detach() * batch["avail_actions"][:, :-1]
            policy /= policy.sum(-1, keepdim=True).clamp_min(1e-10)
            rewards = (th.gather(counterfactual, 3, batch["actions"][:, :-1]).squeeze(3)
                       - (policy * counterfactual).sum(-1))
        else:
            if snapshot.args.standardise_rewards:
                rewards = (rewards - snapshot.rew_ms.mean) / th.sqrt(snapshot.rew_ms.var)
            rewards = rewards.expand(-1, -1, snapshot.n_agents)
        values = snapshot.target_critic(batch).squeeze(3)
        if snapshot.args.standardise_returns:
            values = values * th.sqrt(return_stats_before.var) + return_stats_before.mean
        targets = snapshot.nstep_returns(
            rewards, agent_mask, bootstrap_mask.expand_as(agent_mask), values, snapshot.args.q_nstep
        )
        if snapshot.args.standardise_returns:
            targets = (targets - snapshot.ret_ms.mean) / th.sqrt(snapshot.ret_ms.var)
        advantages = (targets - snapshot.critic(batch)[:, :-1].squeeze(3)) * agent_mask
    for_loss = pi.clone()
    for_loss[agent_mask == 0] = 1
    log_taken = th.log(th.gather(for_loss, 3, batch["actions"][:, :-1]).squeeze(3) + 1e-10)
    terms = advantages.detach() * log_taken * agent_mask
    actual = terms.sum((0, 1)) / agent_mask.sum()
    discount = snapshot.args.gamma ** th.arange(terms.shape[1], device=terms.device, dtype=terms.dtype)
    aligned = (terms * discount[None, :, None]).sum((0, 1)) / batch.batch_size
    return {"actual": gradient_vectors(actual.unbind(), snapshot.mac.parameters()),
            "objective_aligned": gradient_vectors(aligned.unbind(), snapshot.mac.parameters())}


class GradientMoments:
    """Float64 streaming moments and squared errors for one reference vector."""
    def __init__(self, reference):
        self.reference = np.asarray(reference, dtype=np.float64)
        self.reference_norm = float(np.linalg.norm(self.reference))
        self.mean = np.zeros_like(self.reference)
        self.count, self.m2, self.squared_error = 0, 0., 0.

    def add(self, gradient):
        gradient = np.asarray(gradient, dtype=np.float64)
        self.count += 1
        delta = gradient - self.mean
        self.mean += delta / self.count
        self.m2 += float(np.sum(delta * (gradient - self.mean)))
        self.squared_error += float(np.sum((gradient - self.reference) ** 2))

    def metrics(self, reference_norm_min=1e-8):
        if self.count < 2:
            raise ValueError("Policy-gradient diagnostics require M >= 2.")
        metrics = {"mse": self.squared_error / self.count,
                   "bias_norm": float(np.linalg.norm(self.mean - self.reference)),
                   "variance": self.m2 / (self.count - 1),
                   "mean_gradient_dot_product": float(np.sum(self.mean * self.reference))}
        norm = self.reference_norm
        valid = np.isfinite(norm) and norm >= reference_norm_min and norm > 0
        metrics["normalized_valid"] = int(valid)
        mean_norm = float(np.linalg.norm(self.mean))
        mean_cosine_valid = valid and np.isfinite(mean_norm) and mean_norm > 0
        metrics["mean_gradient_cosine_valid"] = int(mean_cosine_valid)
        if valid:
            metrics.update({"normalized_mse": metrics["mse"] / norm / norm,
                            "normalized_bias_norm": metrics["bias_norm"] / norm,
                            "normalized_variance": metrics["variance"] / norm / norm,
                            "mean_gradient_norm_ratio": mean_norm / norm,
                            "normalized_mean_gradient_dot_product": float(np.sum(
                                (self.mean / norm) * (self.reference / norm)
                            ))})
            if mean_cosine_valid:
                metrics["mean_gradient_cosine_similarity"] = float(np.clip(
                    np.sum((self.mean / mean_norm) * (self.reference / norm)), -1., 1.
                ))
        return metrics


def actor_parameter_vector(mac):
    """Independent float64 copy, in the same parameter order as gradient_vectors."""
    return np.concatenate([p.detach().double().cpu().numpy().reshape(-1) for p in mac.parameters()])


def optimizer_step_metrics(reference, update, return_before, return_after, norm_min):
    """Raw and relative effects of the actual shared-actor displacement."""
    reference_norm, update_norm = float(np.linalg.norm(reference)), float(np.linalg.norm(update))
    predicted = float(np.dot(reference, update))
    actual = float(return_after - return_before)
    metrics = {"update_norm": update_norm, "predicted_gain": predicted,
               "actual_gain": actual, "nonlinear_residual": actual - predicted}
    valid = np.isfinite(reference_norm) and reference_norm >= norm_min
    alignment_valid = valid and np.isfinite(update_norm) and update_norm >= norm_min
    metrics["normalized_valid"] = int(valid)
    metrics["update_alignment_valid"] = int(alignment_valid)
    if valid:
        metrics["normalized_update_norm"] = update_norm / reference_norm
        for name in ("predicted_gain", "actual_gain", "nonlinear_residual"):
            metrics[f"normalized_{name}"] = metrics[name] / reference_norm / reference_norm
    if alignment_valid:
        metrics["update_alignment"] = float(np.clip(
            np.dot(reference / reference_norm, update / update_norm), -1., 1.
        ))
    return metrics


class PolicyGradientDiagnostics:
    def __init__(self, args, logger):
        self.args, self.logger = args, logger
        self.enabled = getattr(args, "pg_diagnostics_enabled", True)
        self.batches = getattr(args, "pg_diagnostics_batches", 16)
        self.interval = getattr(args, "pg_diagnostics_interval", 100000)
        self.reference_norm_min = getattr(args, "pg_diagnostics_reference_norm_min", 1e-8)
        if self.enabled and (not isinstance(self.batches, int) or self.batches < 2):
            raise ValueError("pg_diagnostics_batches must be an integer >= 2.")
        if self.enabled and (not isinstance(self.interval, int) or self.interval < 1):
            raise ValueError("pg_diagnostics_interval must be a positive integer.")
        if self.enabled and (not isinstance(self.reference_norm_min, (int, float))
                             or not np.isfinite(self.reference_norm_min) or self.reference_norm_min <= 0):
            raise ValueError("pg_diagnostics_reference_norm_min must be finite and positive.")
        self.next_step = 0 if getattr(args, "pg_diagnostics_initial", True) else self.interval
        self.initialized = False
        self.pending = False
        self._actor_step_pending = False
        self._actor_step_snapshot = None

    def skip(self, reason):
        self.enabled = self.pending = False
        self._actor_step_pending = False
        self._actor_step_snapshot = None
        self.logger.console_logger.info(f"Policy-gradient diagnostics skipped: {reason}")

    def begin_update(self, learner, batch, t_env):
        self.pending = False
        self._actor_step_pending = False
        self._actor_step_snapshot = None
        if not self.enabled or t_env < self.next_step:
            return
        try:
            with preserve_rng():
                if not self.initialized:
                    kind = type(learner).__name__
                    if kind not in {"ActorCriticLearner", "DRMAA2CGTLearner", "LearnMAA2CGTLearner"}:
                        raise ValueError(f"unsupported learner {kind}")
                    if (getattr(self.args, "use_rnn", True) or getattr(self.args, "obs_last_action", True)
                            or getattr(self.args, "mac", "basic_mac") != "basic_mac"
                            or not self.args.common_reward
                            or self.args.agent_output_type != "pi_logits"
                            or self.args.action_selector != "soft_policies"
                            or self.args.critic_type not in {"cv_critic", "cv_critic_ns"}):
                        raise ValueError("exact state-table evaluation requires a state-based BasicMAC soft policy, common rewards and a CentralV critic")
                    if any(isinstance(module, (th.nn.modules.dropout._DropoutNd, th.nn.modules.batchnorm._BatchNorm))
                           for module in learner.mac.agent.modules()):
                        raise ValueError("stochastic or batch-dependent actor layers lack an exact state-table policy")
                    name = getattr(self.args, "dynamics_adapter", None)
                    oracle_name = getattr(self.args, "ground_truth_reward_oracle", None)
                    if not name or not oracle_name:
                        raise ValueError("no dynamics_adapter / ground_truth_reward_oracle configured")
                    self.adapter = build_dynamics_adapter(name, self.args)
                    self.oracle = build_reward_oracle(oracle_name, self.args)
                    self.spec = self.adapter.get_diagnostic_spec()
                    if not self.spec or self.spec.get("objective") != "discounted":
                        raise ValueError("adapter must declare a discounted task with collection-cutoff sampling semantics")
                    horizon = self.spec.get("collection_horizon")
                    training_horizon = getattr(self.args, "episode_limit", self.args.env_args.get("time_limit"))
                    if not isinstance(horizon, int) or horizon < 1 or horizon != training_horizon:
                        raise ValueError("adapter collection horizon does not match the training environment")
                    if self.spec.get("boundary") != "terminal_or_limit":
                        raise ValueError("unmodeled termination/truncation semantics")
                    if self.spec.get("reward_mode") not in {"deterministic", "stochastic"}:
                        raise ValueError("adapter must declare deterministic rewards or a stochastic reward sampler")
                    if not 0 <= self.args.gamma < 1:
                        raise ValueError("discounted collection-cutoff objective requires gamma < 1")
                    self.transitions, _, self.rewards = self.adapter.get_effective_transitions_and_rewards(self.oracle)
                    self.initialized = True
                    self.logger.console_logger.info(
                        f"Policy-gradient diagnostics: objective={self.spec['objective']}, "
                        f"collection_horizon={horizon}, M={self.batches}; actual bias includes weighting/normalization mismatch."
                    )
                filled = batch["filled"].squeeze(-1).bool()
                indices = self.adapter.states_to_indices(batch["state"][filled])
                inputs = self.adapter.get_policy_inputs()
                for name in ("state", "obs", "avail_actions"):
                    expected = th.as_tensor(inputs[name], device=indices.device)[indices]
                    actual = batch[name][filled]
                    if self.spec.get("terminal_observation_aliases") and name in {"state", "obs"}:
                        # Collection may retain player positions after the task becomes absorbing.
                        active = indices != self.adapter.get_terminal_state()
                        expected, actual = expected[active], actual[active]
                    if expected.shape != actual.shape or not th.allclose(expected.to(actual.dtype), actual):
                        raise ValueError(f"adapter {name} encoding does not match training replay inputs")
                self.t_env = int(t_env)
                self.scheme = copy.deepcopy(batch.scheme)
                self.pending = True
        except (ValueError, NotImplementedError, KeyError) as exc:
            self.skip(str(exc))

    def capture_and_run(self, learner, return_stats_before):
        if not self.pending:
            return
        self.pending = False
        self.next_step = (self.t_env // self.interval + 1) * self.interval
        start = time.perf_counter()
        try:
            with preserve_rng():
                snapshot = copy.copy(learner)
                snapshot.args = copy.deepcopy(learner.args)
                snapshot.mac = copy_mac(learner.mac)
                snapshot.critic = copy.deepcopy(learner.critic)
                snapshot.target_critic = copy.deepcopy(learner.target_critic)
                snapshot.agent_params = list(snapshot.mac.parameters())
                snapshot.critic_params = list(snapshot.critic.parameters())
                snapshot.agent_optimiser = snapshot.critic_optimiser = None
                snapshot._pg_diagnostics = None
                for name in ("rew_ms", "ret_ms"):
                    if hasattr(learner, name):
                        setattr(snapshot, name, copy.deepcopy(getattr(learner, name)))
                snapshot.reward_oracle = copy.deepcopy(getattr(learner, "reward_oracle", self.oracle))
                snapshot.adapter = self.adapter
                if hasattr(learner, "Phi"):
                    snapshot.Phi = learner.Phi.detach().clone()
                    snapshot.potential_solver = SimpleNamespace(L=learner.potential_solver.L.copy())
                reference, _ = exact_task_gradient(snapshot.mac, self.adapter, self.transitions,
                                                   self.rewards, self.args.gamma, self.spec)
                def groups(vectors):
                    return {"shared": vectors.sum(0)}
                references = groups(reference)
                moments = {version: {name: GradientMoments(vector) for name, vector in references.items()}
                           for version in ("actual", "objective_aligned")}
                with th.no_grad():
                    policy = tabular_policy(snapshot.mac, self.adapter).double().cpu().numpy()
                seeds = np.random.SeedSequence([getattr(self.args, "seed", 0), self.t_env, 0x504744]).spawn(self.batches)
                batch_size = getattr(self.args, "batch_size", None)
                if not isinstance(batch_size, int) or batch_size < 1:
                    raise ValueError("a positive training batch_size is required")
                for seed in seeds:
                    batch = model_batch(self.adapter, self.oracle, self.spec, policy, batch_size, self.scheme,
                                        next(iter(snapshot.mac.parameters())).device, np.random.default_rng(seed),
                                        truncation_as_termination=self.args.truncation_as_termination)
                    estimates = frozen_estimator_gradients(snapshot, batch, return_stats_before,
                                                           type(learner).__name__)
                    for version, vectors in estimates.items():
                        for name, vector in groups(vectors).items():
                            moments[version][name].add(vector)
                scalars = {f"pg_diagnostics/{version}/{name}/{metric}": value
                           for version, buckets in moments.items() for name, moment in buckets.items()
                           for metric, value in moment.metrics(self.reference_norm_min).items()}
                scalars["pg_diagnostics/reference_gradient_norm"] = float(np.linalg.norm(reference.sum(0)))
            self._runtime_seconds = time.perf_counter() - start
            for name, value in scalars.items():
                self.logger.log_stat(name, value, self.t_env)
            self._actor_step_pending = True
        except (ValueError, NotImplementedError, KeyError, np.linalg.LinAlgError) as exc:
            self.skip(str(exc))

    def before_actor_step(self, learner):
        """Snapshot immediately before the real step, without touching .grad."""
        if not self.enabled or not self._actor_step_pending:
            return
        self._actor_step_pending = False
        start = time.perf_counter()
        try:
            with preserve_rng():
                mac = copy_mac(learner.mac)
                before = actor_parameter_vector(mac)
                reference, evaluation = exact_task_gradient(
                    mac, self.adapter, self.transitions, self.rewards, self.args.gamma, self.spec
                )
                self._actor_step_snapshot = (before, reference.sum(0), evaluation.expected_return)
            self._runtime_seconds += time.perf_counter() - start
        except (ValueError, NotImplementedError, KeyError, np.linalg.LinAlgError) as exc:
            self.skip(str(exc))

    def after_actor_step(self, learner):
        """Measure the observed displacement and original-task return change."""
        if self._actor_step_snapshot is None:
            return
        before, reference, return_before = self._actor_step_snapshot
        self._actor_step_snapshot = None
        start = time.perf_counter()
        try:
            with preserve_rng(), th.no_grad():
                mac = copy_mac(learner.mac)
                update = actor_parameter_vector(mac) - before
                policy = tabular_policy(mac, self.adapter).double().cpu().numpy()
                policy /= policy.sum(axis=-1, keepdims=True)
                evaluation = evaluate_task(
                    self.adapter, self.transitions, self.rewards, policy, self.args.gamma, self.spec
                )
                metrics = optimizer_step_metrics(reference, update, return_before,
                                                 evaluation.expected_return, self.reference_norm_min)
            self._runtime_seconds += time.perf_counter() - start
            for name, value in metrics.items():
                self.logger.log_stat(f"pg_diagnostics/optimizer_step/shared/{name}", value, self.t_env)
            self.logger.log_stat("pg_diagnostics/runtime_seconds", self._runtime_seconds, self.t_env)
        except (ValueError, NotImplementedError, KeyError, np.linalg.LinAlgError) as exc:
            self.skip(str(exc))
