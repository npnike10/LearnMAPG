"""Oracle n-step MAPPO variants. DAE-inspired weighting is relative to target start."""
from itertools import product

import torch

from learners.ppo_learner import PPOLearner
from utils.reward_oracles import build_reward_oracle
from utils.lbf_ground_truth_reward import calculate_exact_lbf_common_reward_batch


class ReplayLBFOracle:
    """Use simulator-state fields already collected by the standard LBF GT runner."""

    context_keys = ("lbf_field", "lbf_agent_positions", "lbf_agent_levels", "lbf_food_spawned")

    def __init__(self, args):
        self.args = args

    def evaluate(self, states, joint, field, positions, levels, spawned):
        team = calculate_exact_lbf_common_reward_batch(
            field, self.args.lbf_field_shape, positions, levels, joint, spawned,
            penalty=self.args.lbf_reward_penalty, normalize_reward=self.args.lbf_normalize_reward,
        ).squeeze(-1)
        return team / joint.size(1) if self.args.reward_scalarisation == "mean" else team


@torch.no_grad()
def conditional_rewards(batch, oracle, *, average_teammates=False, context_keys=()):
    """Integrate the chosen agents' legal actions under the recorded product policy."""
    # A successor observation is recorded exactly once for each executed transition.
    valid = batch["filled"][:, 1:, 0].bool()
    states = batch["state"][:, :-1][valid]
    actions = batch["actions"][:, :-1, :, 0][valid]
    legal = batch["avail_actions"][:, :-1][valid].bool()
    probs = batch["behavior_probs"][:, :-1][valid].detach()
    contexts = [batch[key][:, :-1][valid] for key in context_keys]
    if (probs.masked_select(~legal) != 0).any() or not torch.allclose(
        probs.sum(-1), torch.ones_like(probs[..., 0])
    ) or (probs < 0).any():
        raise ValueError("Expected normalized collection probabilities on legal actions.")
    result = probs.new_zeros(actions.shape)
    agents = range(actions.size(1))
    for focal in agents:
        averaged = [i for i in agents if i != focal] if average_teammates else [focal]
        for alternative in product(range(probs.size(-1)), repeat=len(averaged)):
            selected = legal[:, averaged, list(alternative)].all(-1)
            if not selected.any():
                continue
            joint = actions[selected].clone()
            joint[:, averaged] = actions.new_tensor(alternative)
            weight = probs[selected][:, averaged, list(alternative)].prod(-1)
            inputs = (states[selected], joint)
            inputs += tuple(context[selected] for context in contexts)
            result[selected, focal] += weight * oracle.evaluate(*inputs)
    padded = probs.new_zeros((*valid.shape, actions.size(1)))
    padded[valid] = result
    return padded


class OraclePPOLearner(PPOLearner):
    average_teammates = False

    def __init__(self, mac, scheme, logger, args):
        super().__init__(mac, scheme, logger, args)
        if not args.common_reward:
            raise ValueError("These targets require a shared team reward.")
        if args.ground_truth_reward_oracle == "lbf" and getattr(args, "use_lbf_ground_truth_reward", False):
            self.oracle = ReplayLBFOracle(args)
            self.context_keys = self.oracle.context_keys
            self.old_mac.read_collection_policy = True
        else:
            self.oracle = build_reward_oracle(args.ground_truth_reward_oracle, args)
            self.context_keys = (("reward_oracle_context",) if args.ground_truth_reward_oracle
                                 in {"rware", "lbf"} else ())

    def train(self, batch, t_env, episode_num):
        self.expectation = conditional_rewards(
            batch, self.oracle, average_teammates=self.average_teammates,
            context_keys=self.context_keys,
        )
        try:
            return super().train(batch, t_env, episode_num)
        finally:
            del self.expectation


class MarginalGTLearner(OraclePPOLearner):
    average_teammates = True

    def nstep_returns(self, rewards, mask, values, nsteps):
        marginal = self.expectation
        if self.args.standardise_rewards:
            marginal = (marginal - self.rew_ms.mean) / self.rew_ms.var.sqrt()
        return super().nstep_returns(marginal, mask, values, nsteps)


class DifferenceGTLearner(OraclePPOLearner):
    def train_critic_sequential(self, critic, target_critic, batch, rewards, mask):
        difference = batch["reward"][:, :-1] - self.expectation
        if self.args.standardise_rewards:
            difference = difference / self.rew_ms.var.sqrt()
        return super().train_critic_sequential(critic, target_critic, batch, difference, mask)


class DAENStepMAPPOGTLearner(OraclePPOLearner):
    def __init__(self, mac, scheme, logger, args):
        super().__init__(mac, scheme, logger, args)
        if not 0 <= args.dae_beta <= 1:
            raise ValueError("dae_beta must be in [0, 1].")

    def nstep_returns(self, rewards, mask, values, nsteps):
        targets = super().nstep_returns(rewards, mask, values, nsteps)
        baseline = self.expectation
        if self.args.standardise_rewards:
            baseline = (baseline - self.rew_ms.mean) / self.rew_ms.var.sqrt()
        baseline = baseline * mask
        for offset in range(min(nsteps, rewards.size(1))):
            length = rewards.size(1) - offset
            weight = self.args.gamma ** offset * self.args.dae_beta ** (offset + 1)
            targets[:, :length] -= weight * baseline[:, offset:]
        return targets
