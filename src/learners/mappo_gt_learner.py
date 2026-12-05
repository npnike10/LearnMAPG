"""Ground-truth marginal and difference rewards for LBF."""
import torch

from learners.ppo_learner import PPOLearner
from utils.lbf_ground_truth_reward import ACTION_LOAD, calculate_exact_lbf_common_reward_batch


class _GroundTruthMAPPOLearner(PPOLearner):
    tasks = {"Foraging-2s-9x9-3p-2f-coop-v3": 3}

    def __init__(self, mac, scheme, logger, args):
        task = args.env_args["key"].split(":")[-1]
        self.requires_all_load = task in {
            "Foraging-2s-9x9-3p-2f-coop-v3", "Foraging-4s-11x11-3p-2f-coop-v3",
        }
        if self.tasks.get(task) != args.n_agents or args.lbf_reward_penalty != 0:
            raise ValueError(f"Unsupported LBF task or reward penalty: {task}")
        if (not args.common_reward or args.reward_scalarisation != "sum"
                or args.action_selector != "soft_policies" or not args.mask_before_softmax):
            raise ValueError("These learners require summed team rewards and masked soft-policy collection.")
        super().__init__(mac, scheme, logger, args)
        self.old_mac.read_collection_policy = True

    def train(self, batch, t_env, episode_num):
        # Three-agent forced-cooperation foods need every player. On the
        # other tasks a subset can collect while the focal agent moves or waits.
        actions = batch["actions"][:, :-1, :, 0]
        with torch.no_grad():
            reward_if_all_load = calculate_exact_lbf_common_reward_batch(
                batch["lbf_field"][:, :-1], self.args.lbf_field_shape,
                batch["lbf_agent_positions"][:, :-1], batch["lbf_agent_levels"][:, :-1],
                torch.full_like(actions, ACTION_LOAD), batch["lbf_food_spawned"][:, :-1],
                penalty=self.args.lbf_reward_penalty, normalize_reward=self.args.lbf_normalize_reward,
            )
            p_load = batch["behavior_probs"][:, :-1, :, ACTION_LOAD].detach()
            if self.requires_all_load:
                self.agent_rewards = self._agent_rewards(reward_if_all_load, actions == ACTION_LOAD, p_load)
            else:
                self.agent_rewards = self._subset_marginals(batch, actions, p_load, reward_if_all_load)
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


    def _subset_marginals(self, batch, actions, p_load, reward_if_all_load):
        # Moving agents cannot move a loader or collect food on this step.
        # Collapse their five non-LOAD actions to one event of mass 1 - p_LOAD.
        # Spawn spacing keeps food loading groups disjoint. With zero penalty, a
        # subset can earn reward only if the full set of loaders earns reward.
        valid = (reward_if_all_load[..., 0] > 0) & batch["filled"][:, 1:, 0].bool()
        rewards = torch.zeros_like(p_load)
        if not valid.any():
            return rewards

        agents = torch.arange(self.n_agents, device=actions.device)
        combinations = torch.arange(2 ** self.n_agents, device=actions.device)
        loads = ((combinations[:, None] >> agents) & 1).bool()
        probs = p_load[valid]
        patterns = loads.long().mul(ACTION_LOAD).expand(len(probs), -1, -1)

        def oracle_input(key):
            state = batch[key][:, :-1][valid]
            return state.unsqueeze(1).expand(-1, len(loads), *state.shape[1:])

        team = calculate_exact_lbf_common_reward_batch(
            oracle_input("lbf_field"), self.args.lbf_field_shape,
            oracle_input("lbf_agent_positions"), oracle_input("lbf_agent_levels"),
            patterns, oracle_input("lbf_food_spawned"),
            penalty=self.args.lbf_reward_penalty, normalize_reward=self.args.lbf_normalize_reward,
        ).squeeze(-1)
        rewards[valid] = self._subset_rewards(team, loads, probs, actions[valid] == ACTION_LOAD, agents)
        return rewards


class MarginalMAPPOGTLearner(_GroundTruthMAPPOLearner):
    tasks = {
        **_GroundTruthMAPPOLearner.tasks,
        "Foraging-4s-11x11-3p-2f-coop-v3": 3,
        "Foraging-7s-20x20-5p-3f-coop-v3": 5,
        "Foraging-20x20-3p-5f-v3": 3,
        "Foraging-20x20-5p-5f-v3": 5,
        "Foraging-7s-30x30-7p-4f-v3": 7,
        "Foraging-7s-20x20-5p-3f-v3": 5,
    }
    center_rewards = True

    def _subset_rewards(self, team, loads, probs, executed_load, agents):
        weights = torch.where(loads, probs[:, None, :], 1 - probs[:, None, :])
        per_agent = []
        for focal in range(self.n_agents):
            teammate_weight = weights[..., agents != focal].prod(-1)
            fixed_action = loads[:, focal] == executed_load[:, focal, None]
            per_agent.append((team * teammate_weight * fixed_action).sum(-1))
        return torch.stack(per_agent, dim=-1)

    def _agent_rewards(self, reward_if_all_load, load, p_load):
        # Keep the focal action fixed and integrate over both teammates.
        return reward_if_all_load * load * p_load.roll(1, -1) * p_load.roll(2, -1)


class DRMAPPOGTLearner(_GroundTruthMAPPOLearner):
    tasks = {
        **_GroundTruthMAPPOLearner.tasks,
        "Foraging-4s-11x11-3p-2f-coop-v3": 3,
        "Foraging-7s-20x20-5p-3f-coop-v3": 5,
        "Foraging-20x20-3p-5f-v3": 3,
    }

    def _subset_rewards(self, team, loads, probs, executed_load, agents):
        bits = 1 << agents
        index = (executed_load.long() * bits).sum(-1, keepdim=True)
        with_load = team.gather(1, index | bits)
        without_load = team.gather(1, index & ~bits)
        return (executed_load.float() - probs) * (with_load - without_load)

    # Subtracting the counterfactual baseline cancels the common reward mean.
    center_rewards = False

    def _agent_rewards(self, reward_if_all_load, load, p_load):
        teammates_load = load.roll(1, -1) & load.roll(2, -1)
        return reward_if_all_load * teammates_load * (load.float() - p_load)
