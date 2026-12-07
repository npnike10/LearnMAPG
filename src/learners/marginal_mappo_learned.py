"""MAPPO with exact conditional expectations of a learned team reward."""
import random
from pathlib import Path

import torch

from learners.ppo_learner import PPOLearner
from modules.rewards.dr_reinforceR_centralized_reward import CentralizedRewardNetwork
from utils.lbf_ground_truth_reward import calculate_exact_lbf_common_reward_batch


@torch.no_grad()
def exact_marginals(predict, states, actions, probs, chunk_size, return_baseline=False):
    """Enumerate raw joint actions once per state, excluding each focal policy factor."""
    batch, agents, choices = probs.shape
    powers = choices ** torch.arange(agents, device=actions.device)
    result = probs.new_zeros(batch, agents)
    baseline = probs.new_zeros(batch) if return_baseline else None
    width = max(1, chunk_size // batch)
    for start in range(0, choices ** agents, width):
        ids = torch.arange(start, min(start + width, choices ** agents), device=actions.device)
        joint = (ids[:, None] // powers) % choices
        joint = joint.expand(batch, -1, -1)
        values = predict(states[:, None].expand(-1, len(ids), -1), joint)
        weights = probs.transpose(1, 2).gather(1, joint)
        if return_baseline:
            baseline += (values * weights.prod(-1)).sum(1)
        ones = torch.ones_like(weights[..., :1])
        left = torch.cat((ones, weights[..., :-1].cumprod(-1)), -1)
        right = torch.cat((weights[..., 1:].flip([-1]).cumprod(-1).flip([-1]), ones), -1)
        result += (values[..., None] * left * right * (joint == actions[:, None])).sum(1)
    return (result, baseline) if return_baseline else result


class PositiveRewardReplay:
    """Uniform replay over observed positive events, including repeats."""

    def __init__(self, seed):
        self.samples = []
        self.distinct = set()
        self.draws = 0
        self.rng = random.Random(seed)

    def remember(self, state, action, reward):
        state = state.detach().cpu().clone()
        action = action.detach().cpu().clone()
        self.samples.append((state, action, reward))
        self.distinct.add((state.numpy().tobytes(), action.numpy().tobytes()))

    def fit_batch(self, states, actions, raw, targets, reward_stats):
        fit_states, fit_actions, fit_targets = states, actions, targets
        if self.samples:
            zeros = (raw == 0).nonzero().flatten()
            if zeros.numel():
                slot = zeros[self.rng.randrange(zeros.numel())]
                state, action, reward = self.rng.choice(self.samples)
                if reward_stats is not None:
                    reward = (reward - reward_stats.mean[0]) / reward_stats.var[0].sqrt()
                fit_states, fit_actions, fit_targets = states.clone(), actions.clone(), targets.clone()
                fit_states[slot], fit_actions[slot], fit_targets[slot] = state, action, reward
                self.draws += 1
        # Only previous fit batches are eligible for this draw.
        for row in (raw > 0).nonzero().flatten().tolist():
            self.remember(states[row], actions[row], raw[row].item())
        return fit_states, fit_actions, fit_targets

    def save(self, path):
        torch.save((self.samples, self.draws, self.rng.getstate()), path)

    def load(self, path):
        samples, self.draws, rng_state = torch.load(path, map_location='cpu')
        self.samples.clear()
        self.distinct.clear()
        for sample in samples:
            self.remember(*sample)
        self.rng.setstate(rng_state)


class MarginalMAPPOLearnedLearner(PPOLearner):
    def __init__(self, mac, scheme, logger, args):
        if not args.common_reward or args.action_selector != "soft_policies" or not args.mask_before_softmax:
            raise ValueError("Learned marginal MAPPO requires a team reward and recorded masked policies")
        super().__init__(mac, scheme, logger, args)
        self.old_mac.read_collection_policy = True
        self.positive_replay = (PositiveRewardReplay(args.seed)
                                if getattr(args, "positive_reward_replay", False) else None)
        self.rewards = CentralizedRewardNetwork(scheme, args).to(args.device)
        self.reward_optimizer = torch.optim.Adam(self.rewards.parameters(), lr=args.lr_R)

    def prepare_agent_rewards(self, batch, rewards, mask, t_env):
        result = torch.zeros_like(rewards)
        actions = batch["actions"][:, :-1, :, 0]
        valid = mask[..., 0].bool() & batch["filled"][:, 1:, 0].bool()
        for t in reversed(range(actions.shape[1])):
            rows = valid[:, t]
            if not rows.any():
                continue
            states = batch["state"][rows, t]
            taken = actions[rows, t]
            probs = batch["behavior_probs"][rows, t]
            predicted = exact_marginals(self.rewards.joint_reward, states, taken, probs,
                                        self.args.joint_batch_size)
            result[rows, t] = predicted
            if (t == actions.shape[1] - 1 and getattr(self.args, "use_lbf_ground_truth_reward", False)
                    and t_env - self.log_stats_t >= self.args.learner_log_interval):
                with torch.no_grad():
                    team = self.rewards.joint_reward(states, taken)
                self._log_prefit_errors(batch, rows, t, states, taken, probs, predicted, team, t_env)
            targets = rewards[rows, t, 0]
            if self.positive_replay is not None:
                states, taken, targets = self.positive_replay.fit_batch(
                    states, taken, batch["reward"][rows, t, 0], targets, getattr(self, "rew_ms", None)
                )
            loss = (self.rewards.joint_reward(states, taken) - targets).square().mean()
            self.reward_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.rewards.parameters(), self.args.grad_norm_)
            self.reward_optimizer.step()
        if self.positive_replay is not None and t_env - self.log_stats_t >= self.args.learner_log_interval:
            self.logger.log_stat("positive_reward_events", len(self.positive_replay.samples), t_env)
            self.logger.log_stat("distinct_positive_state_actions", len(self.positive_replay.distinct), t_env)
            self.logger.log_stat("positive_reward_replay_draws", self.positive_replay.draws, t_env)
        return result

    @torch.no_grad()
    def _log_prefit_errors(self, batch, rows, t, states, actions, probs, predicted, team, t_env):
        # Last transitions of the fresh rollout, before any fit on this batch.
        def oracle(_, joint):
            def expand(key):
                data = batch[key][rows, t]
                return data[:, None].expand(-1, joint.shape[1], *data.shape[1:])
            return calculate_exact_lbf_common_reward_batch(
                expand("lbf_field"), self.args.lbf_field_shape, expand("lbf_agent_positions"),
                expand("lbf_agent_levels"), joint, expand("lbf_food_spawned"),
                penalty=self.args.lbf_reward_penalty, normalize_reward=self.args.lbf_normalize_reward,
            ).squeeze(-1)
        truth = exact_marginals(oracle, states, actions, probs, self.args.joint_batch_size)
        if self.args.reward_scalarisation == "mean":
            truth = truth / self.n_agents
        if self.args.standardise_rewards:
            scale = self.rew_ms.var.sqrt()
            team = team * scale + self.rew_ms.mean
            predicted = predicted * scale + self.rew_ms.mean
        for key, error in [("team", team - batch["reward"][rows, t, 0]),
                           ("marginal", predicted - truth)]:
            self.logger.log_stat("heldout_" + key + "_rmse", error.square().mean().sqrt().item(), t_env)

    def save_models(self, path):
        super().save_models(path)
        if self.positive_replay is not None:
            self.positive_replay.save(Path(path) / "positive_replay.th")
        stats = {name: vars(getattr(self, name)) for name in ("rew_ms", "ret_ms") if hasattr(self, name)}
        torch.save((self.rewards.state_dict(), self.reward_optimizer.state_dict(), stats),
                   Path(path) / "marginal_reward.th")

    def load_models(self, path):
        super().load_models(path)
        if self.positive_replay is not None:
            self.positive_replay.load(Path(path) / "positive_replay.th")
        model, optimizer, stats = torch.load(Path(path) / "marginal_reward.th", map_location=self.args.device)
        self.rewards.load_state_dict(model)
        self.reward_optimizer.load_state_dict(optimizer)
        for name, values in stats.items():
            vars(getattr(self, name)).update(values)
