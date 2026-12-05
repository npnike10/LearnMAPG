"""Ground-truth marginal and difference rewards on three-player cooperative LBF."""
import torch

from learners.ppo_learner import PPOLearner
from utils.lbf_ground_truth_reward import ACTION_LOAD, calculate_exact_lbf_common_reward_batch


class _GroundTruthMAPPOLearner(PPOLearner):
    def __init__(self, mac, scheme, logger, args):
        if (args.env_args["key"].split(":")[-1] != "Foraging-2s-9x9-3p-2f-coop-v3"
                or args.n_agents != 3 or args.lbf_reward_penalty != 0):
            raise ValueError("These rewards require the 9×9 three-player forced-cooperation task with zero penalty.")
        if (not args.common_reward or args.reward_scalarisation != "sum"
                or args.action_selector != "soft_policies" or not args.mask_before_softmax):
            raise ValueError("These learners require summed team rewards and masked soft-policy collection.")
        super().__init__(mac, scheme, logger, args)
        self.old_mac.read_collection_policy = True

    def train(self, batch, t_env, episode_num):
        # Each food requires all three players. The only joint action with
        # nonzero reward is (LOAD, LOAD, LOAD), so one oracle query per state
        # suffices for either exact policy expectation.
        actions = batch["actions"][:, :-1, :, 0]
        with torch.no_grad():
            reward_if_all_load = calculate_exact_lbf_common_reward_batch(
                batch["lbf_field"][:, :-1], self.args.lbf_field_shape,
                batch["lbf_agent_positions"][:, :-1], batch["lbf_agent_levels"][:, :-1],
                torch.full_like(actions, ACTION_LOAD), batch["lbf_food_spawned"][:, :-1],
                penalty=self.args.lbf_reward_penalty, normalize_reward=self.args.lbf_normalize_reward,
            )
            self.agent_rewards = self._agent_rewards(
                reward_if_all_load, actions == ACTION_LOAD,
                batch["behavior_probs"][:, :-1, :, ACTION_LOAD].detach(),
            )
        try:
            return super().train(batch, t_env, episode_num)
        finally:
            self.agent_rewards = None

    def train_critic_sequential(self, critic, target_critic, batch, rewards, mask):
        # PPO updates the running team statistics once before its first epoch.
        agent_rewards = self.agent_rewards
        if self.args.standardise_rewards:
            if self.center_rewards:
                agent_rewards = agent_rewards - self.rew_ms.mean
            agent_rewards = agent_rewards / self.rew_ms.var.sqrt()
        return super().train_critic_sequential(critic, target_critic, batch, agent_rewards, mask)


class MarginalMAPPOGTLearner(_GroundTruthMAPPOLearner):
    center_rewards = True

    def _agent_rewards(self, reward_if_all_load, load, p_load):
        # Keep the focal action fixed and integrate over both teammates.
        return reward_if_all_load * load * p_load.roll(1, -1) * p_load.roll(2, -1)


class DRMAPPOGTLearner(_GroundTruthMAPPOLearner):
    # Subtracting the counterfactual baseline cancels the common reward mean.
    center_rewards = False

    def _agent_rewards(self, reward_if_all_load, load, p_load):
        teammates_load = load.roll(1, -1) & load.roll(2, -1)
        return reward_if_all_load * teammates_load * (load.float() - p_load)
