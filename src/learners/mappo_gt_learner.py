"""PPO with oracle difference or marginal rewards."""
import torch

from learners.ppo_learner import PPOLearner
from utils.reward_oracles import build_replay_reward_evaluator
from utils.lbf_ground_truth_reward import ACTION_LOAD, calculate_exact_lbf_common_reward_batch


class _GroundTruthMAPPOLearner(PPOLearner):
    def __init__(self, mac, scheme, logger, args):
        if not args.common_reward or args.action_selector != "soft_policies" or not args.mask_before_softmax:
            raise ValueError("Oracle PPO requires a common reward and a recorded masked policy.")
        super().__init__(mac, scheme, logger, args)
        self.old_mac.read_collection_policy = True

    def train(self, batch, t_env, episode_num):
        with torch.no_grad():
            self.agent_rewards = self._compute_agent_rewards(batch)
        try:
            return super().train(batch, t_env, episode_num)
        finally:
            self.agent_rewards = None

    def train_critic_sequential(self, critic, target_critic, batch, rewards, mask, bootstrap_mask):
        # PPO updates the running team statistics once before its first epoch.
        agent_rewards = self.agent_rewards
        if self.args.standardise_rewards:
            if self.center_rewards:
                agent_rewards = agent_rewards - self.rew_ms.mean
            agent_rewards = agent_rewards / self.rew_ms.var.sqrt()
        return super().train_critic_sequential(critic, target_critic, batch, agent_rewards, mask, bootstrap_mask)


class CollectedMAPPOLearner(_GroundTruthMAPPOLearner):
    """Use rewards computed from the simulator state at action selection."""

    def __init__(self, mac, scheme, logger, args):
        super().__init__(mac, scheme, logger, args)
        self.center_rewards = args.gt_reward == "marginal"

    def _compute_agent_rewards(self, batch):
        return batch["collected_gt_reward"][:, :-1].detach()


class MarginalMAPPOGTLearner(_GroundTruthMAPPOLearner):
    tasks = {
        "Foraging-2s-9x9-3p-2f-coop-v3": 3,
        "Foraging-4s-11x11-3p-2f-coop-v3": 3,
        "Foraging-7s-20x20-5p-3f-coop-v3": 5,
        "Foraging-20x20-3p-5f-v3": 3,
        "Foraging-20x20-5p-5f-v3": 5,
        "Foraging-2s-11x11-3p-2f-coop-v3": 3,
        "Foraging-8s-25x25-8p-5f-v3": 8,
        "Foraging-9s-35x35-16p-10f-v3": 16,
        "Foraging-7s-30x30-7p-4f-v3": 7,
        "Foraging-7s-20x20-5p-3f-v3": 5,
    }
    center_rewards = True

    def __init__(self, mac, scheme, logger, args):
        task = args.env_args["key"].split(":")[-1]
        self.requires_all_load = task in {
            "Foraging-2s-9x9-3p-2f-coop-v3", "Foraging-4s-11x11-3p-2f-coop-v3",
            "Foraging-2s-11x11-3p-2f-coop-v3",
        }
        if args.reward_scalarisation != "sum":
            raise ValueError("LBF marginal MAPPO requires summed team rewards.")
        if self.tasks.get(task) != args.n_agents or args.lbf_reward_penalty != 0:
            raise ValueError(f"Unsupported LBF task or reward penalty: {task}")
        super().__init__(mac, scheme, logger, args)

    def _compute_agent_rewards(self, batch):
        # Three-agent forced-cooperation foods need every player. On the
        # other tasks a subset can collect while the focal agent moves or waits.
        actions = batch["actions"][:, :-1, :, 0]
        reward_if_all_load = calculate_exact_lbf_common_reward_batch(
            batch["lbf_field"][:, :-1], self.args.lbf_field_shape,
            batch["lbf_agent_positions"][:, :-1], batch["lbf_agent_levels"][:, :-1],
            torch.full_like(actions, ACTION_LOAD), batch["lbf_food_spawned"][:, :-1],
            penalty=self.args.lbf_reward_penalty, normalize_reward=self.args.lbf_normalize_reward,
        )
        p_load = batch["behavior_probs"][:, :-1, :, ACTION_LOAD].detach()
        if self.requires_all_load:
            return self._agent_rewards(reward_if_all_load, actions == ACTION_LOAD, p_load)
        return self._subset_marginals(batch, actions, p_load, reward_if_all_load)

    def _loader_subsets(self, batch, actions, p_load, reward_if_all_load):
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


    def _subset_marginals(self, batch, actions, p_load, reward_if_all_load):
        if self.n_agents != 16:
            return self._loader_subsets(batch, actions, p_load, reward_if_all_load)
        # Food spacing makes the team reward additive over foods. Multiple
        # players can share an adjacent cell, so gather by player identity.
        valid = (reward_if_all_load[..., 0] > 0) & batch["filled"][:, 1:, 0].bool()
        result = torch.zeros_like(p_load)
        if not valid.any():
            return result
        fields = batch["lbf_field"][:, :-1][valid].reshape(-1, *self.args.lbf_field_shape)
        state, row, col = (fields > 0).nonzero(as_tuple=True)
        positions = batch["lbf_agent_positions"][:, :-1][valid][state]
        distance = (positions - torch.stack((row, col), -1)[:, None]).abs().sum(-1)
        adjacent = distance == 1
        counts = adjacent.sum(-1)
        levels = batch["lbf_agent_levels"][:, :-1][valid]
        spawned = batch["lbf_food_spawned"][:, :-1][valid].reshape(-1)
        probabilities = p_load[valid]
        executed = actions[valid] == ACTION_LOAD
        summed = torch.zeros_like(probabilities)
        for count in counts.unique().tolist():
            if count == 0:
                continue
            slots = torch.arange(count, device=actions.device)
            loads = ((torch.arange(1 << count, device=actions.device)[:, None] >> slots) & 1).bool()
            # Bound the number of patterns materialized at once for crowded foods.
            for foods in (counts == count).nonzero().flatten().split(max(1, 65536 // len(loads))):
                states = state[foods]
                agents = adjacent[foods].nonzero()[:, 1].reshape(-1, count)
                food = fields[states, row[foods], col[foods]]
                strength = (loads * levels[states].gather(1, agents)[:, None]).sum(-1)
                team = (strength >= food[:, None]) * food[:, None]
                if self.args.lbf_normalize_reward:
                    team = team / spawned[states, None]
                else:
                    team = team * strength
                probs = probabilities[states].gather(1, agents)
                weights = torch.where(loads, probs[:, None], 1 - probs[:, None])
                mean = (team * weights.prod(-1)).sum(-1)
                conditional = mean[:, None].expand(-1, self.n_agents).clone()
                fixed = self._subset_rewards(team, loads, probs, executed[states].gather(1, agents), slots)
                conditional.scatter_(1, agents, fixed)
                summed.index_add_(0, states, conditional)
        result[valid] = summed
        return result

    def _subset_rewards(self, team, loads, probs, executed_load, agents):
        weights = torch.where(loads, probs[:, None, :], 1 - probs[:, None, :])
        per_agent = []
        for focal in range(loads.size(1)):
            teammate_weight = weights[..., agents != focal].prod(-1)
            fixed_action = loads[:, focal] == executed_load[:, focal, None]
            per_agent.append((team * teammate_weight * fixed_action).sum(-1))
        return torch.stack(per_agent, dim=-1)

    def _agent_rewards(self, reward_if_all_load, load, p_load):
        # Keep the focal action fixed and integrate over both teammates.
        return reward_if_all_load * load * p_load.roll(1, -1) * p_load.roll(2, -1)


class DRMAPPOGTLearner(_GroundTruthMAPPOLearner):
    """Hold teammates fixed and integrate over the focal agent's recorded policy."""

    center_rewards = False

    def __init__(self, mac, scheme, logger, args):
        super().__init__(mac, scheme, logger, args)
        self.evaluate = build_replay_reward_evaluator(args)

    def _compute_agent_rewards(self, batch):
        probs = batch["behavior_probs"][:, :-1]
        result = torch.zeros_like(probs[..., 0])
        episodes, times = batch["filled"][:, 1:, 0].nonzero(as_tuple=True)
        if not episodes.numel():
            return result
        actions = batch["actions"][episodes, times, :, 0].long()
        policy = probs[episodes, times]
        observed = batch["reward"][episodes, times, 0]
        executed = self.evaluate(batch, episodes, times, actions)
        # Accumulate the change from the executed action. A constant reward
        # then cancels exactly, even with finite-precision policy weights.
        changes = torch.zeros_like(policy)
        alternatives = torch.arange(policy.size(-1), device=actions.device)
        queries = ((policy > 0) & (actions[..., None] != alternatives)).nonzero()
        for chunk in queries.split(1024):
            if not chunk.numel():
                continue
            row, agent, action = chunk.unbind(1)
            joint = actions[row]
            joint[torch.arange(len(row), device=row.device), agent] = action
            value = self.evaluate(batch, episodes[row], times[row], joint)
            changes[row, agent, action] = executed[row] - value
        result[episodes, times] = (observed - executed)[:, None] + (policy * changes).sum(-1)
        return result
