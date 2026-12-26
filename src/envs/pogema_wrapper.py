"""EPyMARL interface to POGEMA's native multi-agent simulator."""

import sys

import numpy as np

from .gymma import reward_aggregation
from .multiagentenv import MultiAgentEnv


class PogemaWrapper(MultiAgentEnv):
    def __init__(self, key, time_limit, seed, common_reward, reward_scalarisation, **options):
        try:
            from pogema import GridConfig, pogema_v0
        except ImportError as exc:
            raise ImportError("Install POGEMA with pip install -r requirements-pogema.txt") from exc

        # GridConfig silently ignores unknown fields. Keep the native action set
        # and let EPyMARL own resets and the single episode limit.
        allowed = {
            "size", "width", "height", "num_agents", "density", "obs_radius",
            "observation_type", "collision_system", "on_target", "map", "agents_xy",
            "targets_xy", "possible_agents_xy", "possible_targets_xy", "empty_outside",
        }
        unknown = options.keys() - allowed
        if unknown:
            raise ValueError(f"Unsupported POGEMA options: {sorted(unknown)}")
        cfg = GridConfig(**options, seed=seed, max_episode_steps=time_limit, integration=None)
        if cfg.max_episode_steps < 1:
            raise ValueError("time_limit must be positive")
        if min(cfg.height, cfg.width) < 2:
            raise ValueError("POGEMA's normalized state requires both grid dimensions >= 2")
        if (cfg.agents_xy is None) != (cfg.targets_xy is None):
            raise ValueError("Supply both agents_xy and targets_xy")
        if (cfg.possible_agents_xy is None) != (cfg.possible_targets_xy is None):
            raise ValueError("Supply both possible_agents_xy and possible_targets_xy")

        self.n_agents = cfg.num_agents
        self.episode_limit = cfg.max_episode_steps
        self._aggregate = reward_aggregation(reward_scalarisation) if common_reward else None
        self._env = pogema_v0(cfg)
        self._n_actions = int(self._env.action_space.n)
        # Native placement shuffles these pools in place. Restore their original
        # order before each reset so a seed always identifies the same scenario.
        self._pools = [
            (pool, pool.copy()) for pool in (cfg.possible_agents_xy, cfg.possible_targets_xy)
            if pool is not None
        ]
        self.seed(seed)

        # Describe the fixed shapes before reset, without consuming a scenario.
        window = (2 * cfg.obs_radius + 1) ** 2
        obstacles = (cfg.height + 2 * cfg.obs_radius) * (cfg.width + 2 * cfg.obs_radius)
        self._state_size = obstacles + 4 * self.n_agents
        self._obs_keys = ()
        self._obs_size = 3 * window
        if cfg.observation_type != "default":
            self._obs_keys = ("obstacles", "agents", "xy", "target_xy")
            self._obs_size = 2 * window + 4
            if cfg.observation_type == "MAPF":
                self._obs_keys += ("global_obstacles", "global_xy", "global_target_xy")
                self._obs_size += obstacles + 4

    def seed(self, seed=None):
        self._rng = np.random.default_rng(seed)
        self._next_seed = seed

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.seed(seed)
        # POGEMA reuses its last seed on an unseeded reset. Give it a fresh
        # seed from this world's private stream after the first episode.
        episode_seed = self._next_seed
        self._next_seed = None
        if episode_seed is None:
            episode_seed = int(self._rng.integers(sys.maxsize))
        for pool, original in self._pools:
            pool[:] = original
        obs, infos = self._env.reset(seed=episode_seed, options=options)
        self._observe(obs, infos)
        return self._obs, {}

    def _observe(self, obs, infos):
        if self._obs_keys:
            parts = [
                np.asarray([row[k] for row in obs], dtype=np.float32).reshape(self.n_agents, -1)
                for k in self._obs_keys
            ]
            self._obs = np.concatenate(parts, axis=1)
        else:
            self._obs = np.asarray(obs, dtype=np.float32).reshape(self.n_agents, self._obs_size)

        # A blocked move remains a legal attempt. Only agents that disappeared
        # after arrival lose their movement actions. Action zero is WAIT.
        self._avail = np.ones((self.n_agents, self._n_actions), dtype=np.int32)
        for i, info in enumerate(infos):
            if not info["is_active"]:
                self._avail[i, 1:] = 0

    def step(self, actions):
        # Soft collision resolution rewrites its input. Replay must retain the
        # original sampled actions, including those that led to blocked moves.
        joint = actions.tolist() if hasattr(actions, "tolist") else list(actions)
        obs, rewards, terminated, truncated, infos = self._env.step(joint)
        self._observe(obs, infos)
        reward = self._aggregate(rewards) if self._aggregate else rewards
        # The runner already counts elapsed world steps as ep_length. POGEMA
        # can report the mean time per agent under the same name.
        metrics = {f"pogema_{k.lower()}": v for k, v in infos[0].get("metrics", {}).items()}
        return self._obs, reward, all(terminated), all(truncated), metrics

    def get_obs(self):
        return self._obs

    def get_obs_agent(self, agent_id):
        return self._obs[agent_id]

    def get_obs_size(self):
        return self._obs_size

    def get_state(self):
        return self._env.get_state().astype(np.float32, copy=False)

    def get_state_size(self):
        return self._state_size

    def get_avail_actions(self):
        return self._avail

    def get_avail_agent_actions(self, agent_id):
        return self._avail[agent_id]

    def get_total_actions(self):
        return self._n_actions

    def render(self):
        return self._env.render()

    def save_replay(self):
        pass

    def close(self):
        self._env.close()
