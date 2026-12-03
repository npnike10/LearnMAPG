from .multiagentenv import MultiAgentEnv
import numpy as np
from gymnasium.spaces import flatdim
import sys
import os

sys.path.append(
    os.path.abspath(
        "3rdparty/multi-agent-emergence-environments/randomized_uncertain_social_preferences"
    )
)
from rusp.env_prisoners_buddy import make_env


class MAEEWrapper(MultiAgentEnv):
    def __init__(self, key=None, time_limit=50, seed=None, common_reward=True,
                 reward_scalarisation="sum", **kwargs):
        self._env = make_env(**kwargs)
        self.episode_limit = time_limit
        self._seed = seed

        self.n_agents = self._env.unwrapped.n_agents
        self._obs = None
        self._info = None
        self.common_reward = common_reward

        if self.common_reward:
            if reward_scalarisation == "sum":
                self.reward_agg_fn = lambda r: sum(r)
            elif reward_scalarisation == "mean":
                self.reward_agg_fn = lambda r: sum(r) / len(r)
            else:
                raise ValueError("Invalid reward_scalarisation: choose 'sum' or 'mean'.")

        self.obs_key = "observation_self"
        self.longest_observation_space = self._env.observation_space.spaces[self.obs_key]
        self.action_key = "action_choose_option"
        self.longest_action_space = max(self._env.action_space.spaces[self.action_key].spaces, key=lambda x: x.n)

    def reset(self, seed=None, options=None):
        obs = self._env.reset()
        self._obs = [o.flatten() for o in obs[self.obs_key]]
        return self._obs

    def step(self, actions):
        obs, reward, done, info = self._env.step(actions)
        self._obs = [o.flatten() for o in obs[self.obs_key]]

        if self.common_reward and isinstance(reward, (list, np.ndarray)):
            reward = float(self.reward_agg_fn(reward))

        terminated = done
        truncated = False  # MAEE uses custom horizons
        self._info = info
        return self._obs, reward, terminated, truncated, info

    def get_obs(self):
        return self._obs

    def get_obs_agent(self, agent_id):
        return self._obs[agent_id]

    def get_obs_size(self):
        return flatdim(self.longest_observation_space)

    def get_state(self):
        return np.concatenate(self._obs).astype(np.float32)

    def get_state_size(self):
        return self.n_agents * flatdim(self.longest_observation_space)

    def get_avail_actions(self):
        return [self.get_avail_agent_actions(i) for i in range(self.n_agents)]

    def get_avail_agent_actions(self, agent_id):
        return [1] * self.longest_action_space.n

    def get_total_actions(self):
        return self.longest_action_space.n

    def render(self):
        return self._env.render()

    def close(self):
        return self._env.close()

    def seed(self, seed=None):
        self._seed = seed
        self._env.reset(seed=seed)

    def save_replay(self):
        pass

    def get_stats(self):
        return {}
