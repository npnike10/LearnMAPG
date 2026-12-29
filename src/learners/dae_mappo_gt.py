"""DAE-MAPPO-GT adapts DAE temporal weighting to MAPPO using oracle rewards."""

from learners.dae_mappo import DAETargetsMixin
from learners.mappo_gt_learner import OraclePPOLearner, replay_difference_rewards
from utils.reward_oracles import build_replay_reward_evaluator


class DAEMAPPOGTLearner(DAETargetsMixin, OraclePPOLearner):
    """Weight the counterfactual subtraction relative to each target's start."""

    def __init__(self, mac, scheme, logger, args):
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

    def _difference_rewards(self, rewards):
        # PPO has already centered and scaled the team reward. The common
        # mean cancels in the difference D = r - b, leaving only its scale.
        if self.args.standardise_rewards:
            return self.agent_rewards / self.rew_ms.var.sqrt()
        return self.agent_rewards
