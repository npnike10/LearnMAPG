"""DAE-MAPPO-GT adapts DAE temporal weighting to MAPPO using oracle rewards."""

import torch

from learners.mappo_gt_learner import OraclePPOLearner, replay_difference_rewards
from utils.reward_oracles import build_replay_reward_evaluator


class DAEMAPPOGTLearner(OraclePPOLearner):
    """Weight the counterfactual subtraction relative to each target's start."""

    def __init__(self, mac, scheme, logger, args):
        if not 0 <= args.dae_beta <= 1:
            raise ValueError("dae_beta must be in [0, 1].")
        super().__init__(mac, scheme, logger, args)
        if "collected_gt_reward" in scheme:
            if args.gt_reward != "difference":
                raise ValueError("DAE requires collected difference rewards.")
            self.evaluate = None
        else:
            self.evaluate = build_replay_reward_evaluator(args)

    def _compute_agent_rewards(self, batch):
        if self.evaluate is None:
            return batch["collected_gt_reward"][:, :-1].detach()
        return replay_difference_rewards(batch, self.evaluate)

    def nstep_returns(self, rewards, mask, bootstrap_mask, values, nsteps):
        # PPO has already centered and scaled the team reward. The common
        # mean cancels in the difference D = r - b, leaving only its scale.
        difference = self.agent_rewards
        if self.args.standardise_rewards:
            difference = difference / self.rew_ms.var.sqrt()

        # Start with weight beta at every offset so the shared n-step code
        # handles all bootstraps and both endpoints use its summation order.
        beta = self.args.dae_beta
        blended = torch.lerp(rewards, difference, beta)
        targets = super().nstep_returns(blended, mask, bootstrap_mask, values, nsteps)

        # At offset k > 0 replace beta by beta**(k+1) in r + beta * (D - r).
        # Each slice aligns the same transition with a different target start.
        delta = torch.where(mask.bool(), difference - rewards, 0.0)
        length = rewards.size(1)
        for offset in range(1, min(nsteps, length)):
            adjustment = self.args.gamma**offset * (beta**(offset + 1) - beta)
            targets[:, :length - offset] += adjustment * delta[:, offset:]
        return targets
