"""Difference-reward multi-agent advantage actor critic."""

import torch as th

from .actor_critic_learner import ActorCriticLearner
from utils.reward_oracles import build_reward_oracle
from utils.rl_utils import build_masks


class DRMAA2CGTLearner(ActorCriticLearner):
    """MAA2C whose critic targets and policy advantages use difference rewards."""

    def __init__(self, mac, scheme, logger, args):
        if not args.common_reward:
            raise ValueError("DRMAA2C-GT requires common_reward=True (a scalar team reward).")
        if not getattr(args, "ground_truth_reward_oracle", None):
            raise ValueError("DRMAA2C-GT requires a ground_truth_reward_oracle.")
        super().__init__(mac, scheme, logger, args)
        self.reward_oracle = build_reward_oracle(args.ground_truth_reward_oracle, args)

    def _counterfactual_rewards(self, batch, actions, mask):
        """Evaluate R(s, (a^-i, a_i')) for all focal agents and actions."""
        valid = mask.squeeze(-1).bool()
        states = batch["state"][:, :-1][valid]
        rewards = states.new_zeros(*valid.shape, self.n_agents, self.n_actions)
        count = states.size(0)
        if count == 0:
            return rewards

        joint = actions[valid].squeeze(-1).long()
        candidates = joint[:, None, None, :].expand(-1, self.n_agents, self.n_actions, -1).clone()
        agents = th.arange(self.n_agents, device=joint.device)
        alternatives = th.arange(self.n_actions, device=joint.device)
        candidates.scatter_(
            -1,
            agents[None, :, None, None].expand(count, -1, self.n_actions, -1),
            alternatives[None, None, :, None].expand(count, self.n_agents, -1, -1),
        )

        def expand_rows(rows):
            return rows[:, None, None, :].expand(
                -1, self.n_agents, self.n_actions, -1
            ).reshape(-1, rows.size(-1))

        inputs = [expand_rows(states), candidates.reshape(-1, self.n_agents)]
        if getattr(self.reward_oracle, "requires_context", False):
            inputs.append(expand_rows(batch["reward_oracle_context"][:, :-1][valid]))
        rewards[valid] = self.reward_oracle.evaluate(*inputs).reshape(count, self.n_agents, self.n_actions)
        return rewards

    def train(self, batch, t_env, episode_num):
        self._pg_diagnostics.begin_update(self, batch, t_env)
        env_rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :-1]
        mask, bootstrap_mask = build_masks(batch)

        if mask.sum() == 0:
            self.logger.log_stat("Mask_Sum_Zero", 1, t_env)
            self.logger.console_logger.error(
                "DRMAA2C-GT Learner: mask.sum() == 0 at t_env {}".format(t_env)
            )
            return

        if self.args.standardise_rewards:
            # Keep MAA2C's running-statistics behavior, then apply the same
            # affine transform to every oracle counterfactual reward.
            self.rew_ms.update(env_rewards)

        agent_mask = mask.repeat(1, 1, self.n_agents)
        critic_mask = agent_mask.clone()

        mac_out = []
        self.mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length - 1):
            mac_out.append(self.mac.forward(batch, t=t))
        pi = th.stack(mac_out, dim=1)

        counterfactual_rewards = self._counterfactual_rewards(batch, actions, mask)
        if self.args.standardise_rewards:
            counterfactual_rewards = (counterfactual_rewards - self.rew_ms.mean) / th.sqrt(
                self.rew_ms.var
            )

        available_actions = batch["avail_actions"][:, :-1].float()
        policy = pi * available_actions
        policy = policy / policy.sum(dim=-1, keepdim=True).clamp_min(1e-10)
        rewards_taken = th.gather(
            counterfactual_rewards, dim=3, index=actions
        ).squeeze(3)
        expected_rewards = (policy * counterfactual_rewards).sum(dim=-1)
        difference_rewards = (rewards_taken - expected_rewards).detach()

        advantages, critic_train_stats = self.train_critic_sequential(
            self.critic, self.target_critic, batch, difference_rewards, critic_mask,
            bootstrap_mask.expand_as(critic_mask),
        )
        advantages = advantages.detach()

        pi_for_loss = pi.clone()
        pi_for_loss[agent_mask == 0] = 1.0
        pi_taken = th.gather(pi_for_loss, dim=3, index=actions).squeeze(3)
        log_pi_taken = th.log(pi_taken + 1e-10)
        entropy = -th.sum(pi_for_loss * th.log(pi_for_loss + 1e-10), dim=-1)
        pg_loss = (
            -(
                (advantages * log_pi_taken + self.args.entropy_coef * entropy)
                * agent_mask
            ).sum()
            / agent_mask.sum()
        )

        self.agent_optimiser.zero_grad()
        pg_loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(
            self.agent_params, self.args.grad_norm_clip
        )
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
            ts_logged = len(critic_train_stats["critic_loss"])
            for key in [
                "critic_loss",
                "critic_grad_norm",
                "td_error_abs",
                "q_taken_mean",
                "target_mean",
            ]:
                self.logger.log_stat(
                    key, sum(critic_train_stats[key]) / ts_logged, t_env
                )
            self.logger.log_stat(
                "difference_reward_mean",
                (difference_rewards * agent_mask).sum().item() / agent_mask.sum().item(),
                t_env,
            )
            self.logger.log_stat(
                "advantage_mean",
                (advantages * agent_mask).sum().item() / agent_mask.sum().item(),
                t_env,
            )
            self.logger.log_stat("pg_loss", pg_loss.item(), t_env)
            self.logger.log_stat("agent_grad_norm", grad_norm.item(), t_env)
            self.logger.log_stat(
                "pi_max",
                (pi.max(dim=-1)[0] * agent_mask).sum().item() / agent_mask.sum().item(),
                t_env,
            )
            self.log_stats_t = t_env
