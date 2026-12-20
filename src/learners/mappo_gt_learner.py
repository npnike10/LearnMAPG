"""PPO with oracle difference or marginal rewards."""
import torch

from learners.ppo_learner import PPOLearner
from utils.reward_oracles import build_replay_reward_evaluator
from utils.lbf_ground_truth_reward import ACTION_LOAD, calculate_exact_lbf_common_reward_batch


class OraclePPOLearner(PPOLearner):
    """Cache one detached oracle calculation per rollout across all PPO epochs."""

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


class _PerStepGTLearner(OraclePPOLearner):
    """Use the same agent reward at every offset of an n-step target."""

    def train_critic_sequential(self, critic, target_critic, batch, rewards, mask, bootstrap_mask):
        # PPO updates the running team statistics once before its first epoch.
        agent_rewards = self.agent_rewards
        if self.args.standardise_rewards:
            if self.center_rewards:
                agent_rewards = agent_rewards - self.rew_ms.mean
            agent_rewards = agent_rewards / self.rew_ms.var.sqrt()
        return super().train_critic_sequential(critic, target_critic, batch, agent_rewards, mask, bootstrap_mask)


class CollectedMAPPOLearner(_PerStepGTLearner):
    """Use rewards computed from the simulator state at action selection."""

    def __init__(self, mac, scheme, logger, args):
        super().__init__(mac, scheme, logger, args)
        self.center_rewards = args.gt_reward == "marginal"

    def _compute_agent_rewards(self, batch):
        return batch["collected_gt_reward"][:, :-1].detach()


class MarginalMAPPOGTLearner(_PerStepGTLearner):
    """Exact conditional team rewards for native, zero-penalty LBF."""

    center_rewards = True
    # Bound enumeration work per batch, independently of the task ID.
    _max_joint_patterns = 256
    _max_food_patterns = 65536

    def __init__(self, mac, scheme, logger, args):
        settings = self._lbf_settings(args)
        # Native LBF's default cooperative food level is the sum of the
        # three weakest players. Explicit food levels can allow a subset.
        self.requires_all_load = (
            args.n_agents == 3 and settings["force_coop"] and settings["max_food_level"] is None
        )
        super().__init__(mac, scheme, logger, args)

    @staticmethod
    def _lbf_settings(args):
        from gymnasium.envs.registration import load_env_creator, registry
        from lbforaging.foraging.environment import Action, ForagingEnv
        from envs.lbforaging_custom import register_custom_lbforaging_envs

        # The parallel runner builds environments in child processes. Resolve
        # the same registration and overrides here without resetting a world.
        register_custom_lbforaging_envs()
        task = args.env_args.get("key", "").split(":")[-1]
        spec = registry.get(task)
        creator = spec.entry_point if spec else None
        if isinstance(creator, str):
            creator = load_env_creator(creator)
        if (args.env != "gymma" or creator is not ForagingEnv or spec.additional_wrappers
                or args.env_args.get("pretrained_wrapper")):
            raise ValueError(f"Marginal MAPPO-GT requires native LBF without custom wrappers: {task}")
        settings = {**spec.kwargs, **args.env_args}
        if args.reward_scalarisation != "sum":
            raise ValueError("LBF marginal MAPPO requires summed team rewards.")
        if not getattr(args, "use_lbf_ground_truth_reward", True):
            raise ValueError("LBF marginal MAPPO requires collection of ground-truth LBF state.")
        if args.lbf_reward_penalty != 0 or settings.get("penalty", 0) != 0:
            raise ValueError("LBF marginal MAPPO requires zero penalty for failed loads.")
        if args.n_actions != len(Action) or Action.LOAD.value != ACTION_LOAD:
            raise ValueError("LBF marginal MAPPO requires the native LBF action space.")
        if args.n_agents < 2 or not torch.as_tensor(settings["min_player_level"]).gt(0).all():
            raise ValueError("LBF marginal MAPPO requires at least two positive-level players.")
        if not torch.as_tensor(settings["min_food_level"]).gt(0).all():
            raise ValueError("LBF marginal MAPPO requires positive food levels.")
        if (settings["players"] != args.n_agents or tuple(settings["field_size"]) != args.lbf_field_shape
                or settings.get("normalize_reward", True) != args.lbf_normalize_reward):
            raise ValueError(f"LBF registration and overrides disagree with the rollout environment: {task}")
        return settings

    def _compute_agent_rewards(self, batch):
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
        if (1 << self.n_agents) <= self._max_joint_patterns:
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
            for foods, loads in self._food_batches(counts, slots):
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

    def _food_batches(self, counts, slots):
        # Bound both dimensions. Shared cells can make even one food exceed
        # the batch budget. Every pattern contributes exactly once.
        count = len(slots)
        foods = (counts == count).nonzero().flatten()
        patterns = 1 << count
        for start in range(0, patterns, self._max_food_patterns):
            stop = min(patterns, start + self._max_food_patterns)
            ids = torch.arange(start, stop, device=slots.device)
            loads = ((ids[:, None] >> slots) & 1).bool()
            for group in foods.split(self._max_food_patterns // len(loads)):
                yield group, loads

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


class DRMAPPOGTLearner(_PerStepGTLearner):
    """Hold teammates fixed and integrate over the focal agent's recorded policy."""

    center_rewards = False

    def __init__(self, mac, scheme, logger, args):
        super().__init__(mac, scheme, logger, args)
        self.evaluate = build_replay_reward_evaluator(args)

    def _compute_agent_rewards(self, batch):
        return replay_difference_rewards(batch, self.evaluate)


def replay_difference_rewards(batch, evaluate):
    """Observed team reward minus the focal policy expectation at each transition."""
    probs = batch["behavior_probs"][:, :-1]
    result = torch.zeros_like(probs[..., 0])
    episodes, times = batch["filled"][:, 1:, 0].nonzero(as_tuple=True)
    if not episodes.numel():
        return result
    actions = batch["actions"][episodes, times, :, 0].long()
    policy = probs[episodes, times]
    observed = batch["reward"][episodes, times, 0]
    executed = evaluate(batch, episodes, times, actions)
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
        value = evaluate(batch, episodes[row], times[row], joint)
        changes[row, agent, action] = executed[row] - value
    result[episodes, times] = (observed - executed)[:, None] + (policy * changes).sum(-1)
    return result
