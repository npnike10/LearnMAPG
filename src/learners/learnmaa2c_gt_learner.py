"""Learnability-maximized state-based PBRS for MAA2C (specification section 8)."""

from pathlib import Path

import torch as th

from utils.tabular_evaluation import tabular_policy
from utils.dynamics_adapters import build_dynamics_adapter
from utils.constrained_tabular_gep import AlignedPotentialSolver
from utils.learnability_pbrs import LearnabilityPotentialSolver
from utils.reward_oracles import build_reward_oracle

from .actor_critic_learner import ActorCriticLearner


def transition_mask(batch):
    """Use exactly the legacy MAA2C/DRMAA2C training mask."""
    mask = batch["filled"][:, :-1].float()
    terminated = batch["terminated"][:, :-1].float()
    mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
    return mask


class LearnMAA2CGTLearner(ActorCriticLearner):
    def __init__(self, mac, scheme, logger, args):
        requirements = {
            "common_reward": True,
            "use_rnn": False,
            "obs_last_action": False,
            "standardise_rewards": False,
            "mac": "basic_mac",
            "agent": "rnn",  # Existing agent uses an MLP when use_rnn=False.
            "agent_output_type": "pi_logits",
            "mask_before_softmax": True,
            "action_selector": "soft_policies",
            "critic_type": "cv_critic",
            "add_value_last_step": True,
        }
        for name, expected in requirements.items():
            if getattr(args, name, None) != expected:
                raise ValueError(f"LearnMAA2C-GT requires {name}={expected!r}.")
        if not getattr(args, "ground_truth_reward_oracle", None):
            raise ValueError("LearnMAA2C-GT requires a ground_truth_reward_oracle.")
        if not getattr(args, "dynamics_adapter", None):
            raise ValueError("LearnMAA2C-GT requires a dynamics_adapter.")
        if not isinstance(args.q_nstep, int) or args.q_nstep < 1:
            raise ValueError("LearnMAA2C-GT requires a positive integer q_nstep.")
        self.adapter = build_dynamics_adapter(args.dynamics_adapter, args)
        self.reward_oracle = build_reward_oracle(args.ground_truth_reward_oracle, args)
        alignment = getattr(args, "gep_alignment", "none")
        solver_type = LearnabilityPotentialSolver
        options = {}
        if alignment == "strict_with_tie_breaking":
            solver_type = AlignedPotentialSolver
            dtype = scheme["reward"].get("dtype", th.float32)
            options = dict(margin=getattr(args, "gep_alignment_margin", 1e-4),
                           feasibility_tol=getattr(args, "gep_feasibility_tol", 1e-7),
                           reward_dtype=th.empty((), dtype=dtype).numpy().dtype)
        elif alignment != "none":
            raise ValueError(f"Unknown gep_alignment {alignment!r}.")
        self.potential_solver = solver_type(
            self.adapter, self.reward_oracle, args.gamma,
            getattr(args, "gep_eps", 1e-6), getattr(args, "gep_scale_tol", 1e-8),
            gep_signal_tol=getattr(args, "gep_signal_tol", 1e-10), **options,
        )
        self._policy_inputs = self.adapter.get_policy_inputs()
        for name in ("state", "obs"):
            shape = scheme[name]["vshape"]
            shape = (shape,) if isinstance(shape, int) else tuple(shape)
            if shape != self._policy_inputs[name].shape[-len(shape):]:
                raise ValueError(f"Adapter {name} encoding does not match replay scheme {shape}.")
        super().__init__(mac, scheme, logger, args)
        self.Phi = th.zeros((self.n_agents, self.adapter.get_num_states()), dtype=th.float64)
        self.last_potential_solution = None
        self.gep_fallback_count = 0
        self._printed_first_update = False

    def _tabular_policy(self):
        """Run the current MAC on all S_nt, independently of sampled episodes."""
        with th.no_grad():
            return tabular_policy(self.mac, self.adapter).double().cpu().numpy()

    def _update_potentials(self, device):
        solution = self.potential_solver.solve(self._tabular_policy())
        self.last_potential_solution = solution
        self.Phi = th.as_tensor(solution.phi, dtype=th.float64, device=device)
        self.gep_fallback_count += int(solution.fallback.sum())

    def _shaped_rewards(self, batch, mask):
        """Use raw rewards plus exact model-expected successor potentials."""
        rewards = batch["reward"][:, :-1]
        # Filtering is for safe PBRS lookup only; do not alter the legacy loss mask.
        valid = (mask.squeeze(-1).bool()
                 & batch["filled"][:, 1:].squeeze(-1).bool())
        current = self.adapter.states_to_indices(batch["state"][:, :-1][valid])
        rows = self.adapter.state_actions_to_row_indices(
            current, batch["actions"][:, :-1][valid].squeeze(-1)
        )
        # P omits the terminal column (Phi(terminal)=0) and is not renormalized.
        # Do not mask this expectation by the sampled termination outcome.
        operator = th.as_tensor(self.potential_solver.L, dtype=th.float64, device=rewards.device)
        phi_nt = self.Phi.to(device=rewards.device, dtype=th.float64)[:, self.adapter.get_non_terminal_states()]
        expected_difference = operator @ phi_nt.transpose(0, 1)
        if isinstance(self.potential_solver, AlignedPotentialSolver):
            # Recheck actual device arithmetic and replay dtype before the critic sees the fit.
            solver = self.potential_solver
            model_reward = th.as_tensor(solver.r_mmdp, device=rewards.device, dtype=rewards.dtype)
            table = (model_reward + expected_difference).to(rewards.dtype).double()
            for agent, pairs in enumerate(solver.pairs):
                gaps = table[pairs.high, agent] - table[pairs.low, agent]
                if not th.all(th.isfinite(gaps) & (gaps >= solver.margin - solver.feasibility_tol)):
                    worst = gaps.argmin().item()
                    raise ValueError(f"Agent {agent}: applied gap {gaps[worst].item()} failed "
                                     f"on model rows {pairs.high[worst]}, {pairs.low[worst]}.")
        shaped = rewards.new_zeros((*rewards.shape[:2], self.n_agents))
        shaped[valid] = (rewards[valid] + expected_difference[rows]).to(rewards.dtype)
        return shaped.detach()

    def train(self, batch, t_env, episode_num):
        self._pg_diagnostics.begin_update(self, batch, t_env)
        mask = transition_mask(batch)
        if mask.sum() == 0:
            self.logger.log_stat("Mask_Sum_Zero", 1, t_env)
            self.logger.console_logger.error(f"LearnMAA2C-GT: mask.sum() == 0 at t_env {t_env}")
            return
        try:
            self._update_potentials(batch["reward"].device)
            rewards = self._shaped_rewards(batch, mask)
        except ValueError as exc:
            raise ValueError(f"Potential update at t_env={t_env}: {exc}") from exc
        if getattr(self.args, "gep_print_first_update", False) and not self._printed_first_update:
            print(self.potential_solver.format_diagnostics(self.last_potential_solution), flush=True)
            self._printed_first_update = True
        agent_mask = mask.repeat(1, 1, self.n_agents)
        critic_mask = agent_mask.clone()
        self.mac.init_hidden(batch.batch_size)
        pi = th.stack([self.mac.forward(batch, t=t)
                       for t in range(batch.max_seq_length - 1)], dim=1)
        advantages, stats = self.train_critic_sequential(
            self.critic, self.target_critic, batch, rewards, critic_mask
        )
        advantages = advantages.detach()
        pi_for_loss = pi.clone()
        pi_for_loss[agent_mask == 0] = 1.0
        taken = th.gather(pi_for_loss, 3, batch["actions"][:, :-1]).squeeze(3)
        log_taken = th.log(taken + 1e-10)
        entropy = -(pi_for_loss * th.log(pi_for_loss + 1e-10)).sum(dim=-1)
        pg_loss = -((advantages * log_taken + self.args.entropy_coef * entropy)
                    * agent_mask).sum() / agent_mask.sum()
        self.agent_optimiser.zero_grad()
        pg_loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(self.agent_params, self.args.grad_norm_clip)
        self._record_actor_grad_norm(grad_norm, t_env)
        self._pg_diagnostics.before_actor_step(self)
        self.agent_optimiser.step()
        self._pg_diagnostics.after_actor_step(self)

        self.critic_training_steps += 1
        if (
            self.args.target_update_interval_or_tau > 1
            and (self.critic_training_steps - self.last_target_update_step)
            / self.args.target_update_interval_or_tau
            >= 1.0
        ):
            self._update_targets_hard()
            self.last_target_update_step = self.critic_training_steps
        elif self.args.target_update_interval_or_tau <= 1.0:
            self._update_targets_soft(self.args.target_update_interval_or_tau)
        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            for name, values in stats.items():
                self.logger.log_stat(name, sum(values) / len(values), t_env)
            for name, value in (("shaped_reward_mean", rewards), ("advantage_mean", advantages),
                                ("pi_max", pi.max(dim=-1).values)):
                self.logger.log_stat(name, (value * agent_mask).sum().item() / agent_mask.sum().item(), t_env)
            self.logger.log_stat("pg_loss", pg_loss.item(), t_env)
            self.logger.log_stat("agent_grad_norm", grad_norm.item(), t_env)
            self.logger.log_stat("potential_abs_max", self.Phi.abs().max().item(), t_env)
            for i, diag in enumerate(self.last_potential_solution.diagnostics):
                if "constrained" in diag:
                    for name in ("constrained", "certified", "min_shaped_gap", "shaped_quotient",
                                 "shaped_regularized_quotient", "upper_bound", "optimality_gap",
                                 "alignment_seconds", "shared_gep_seconds"):
                        self.logger.log_stat(f"gep_agent_{i}_{name}", diag[name], t_env)
            self.logger.log_stat("gep_fallback_agents", int(self.last_potential_solution.fallback.sum()), t_env)
            self.logger.log_stat("gep_fallback_count", self.gep_fallback_count, t_env)
            self.log_stats_t = t_env

    def save_models(self, path):
        super().save_models(path)
        # Potentials are derived from the actor; critic units and update timing
        # are training state and must survive a checkpoint restart.
        state = {
            "target_critic": self.target_critic.state_dict(),
            "critic_training_steps": self.critic_training_steps,
            "last_target_update_step": self.last_target_update_step,
            "gep_fallback_count": self.gep_fallback_count,
        }
        if isinstance(self.potential_solver, AlignedPotentialSolver) and self.potential_solver.previous is not None:
            state["alignment_warm_start"] = th.from_numpy(self.potential_solver.previous)
        if self.args.standardise_returns:
            state["return_stats"] = {name: getattr(self.ret_ms, name)
                                     for name in ("mean", "var", "count")}
        th.save(state, Path(path) / "learnmaa2c_gt.th")

    def load_models(self, path):
        super().load_models(path)
        device = next(iter(self.critic.parameters())).device
        state = th.load(Path(path) / "learnmaa2c_gt.th", map_location=device, weights_only=True)
        self.target_critic.load_state_dict(state["target_critic"])
        if isinstance(self.potential_solver, AlignedPotentialSolver):
            previous = state.get("alignment_warm_start")
            self.potential_solver.previous = previous.cpu().numpy() if previous is not None else None
        for name in ("critic_training_steps", "last_target_update_step", "gep_fallback_count"):
            setattr(self, name, state[name])
        if self.args.standardise_returns:
            if "return_stats" not in state:
                raise ValueError("Checkpoint has no return statistics; use standardise_returns=False.")
            for name, value in state["return_stats"].items():
                if isinstance(value, th.Tensor):
                    value = value.to(self.ret_ms.mean.device)
                setattr(self.ret_ms, name, value)
