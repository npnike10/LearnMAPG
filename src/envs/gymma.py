from collections.abc import Iterable
import warnings

import gymnasium as gym
from gymnasium.spaces import flatdim
from gymnasium.wrappers import TimeLimit
import numpy as np

from .multiagentenv import MultiAgentEnv
from .wrappers import FlattenObservation
from .lbforaging_custom import register_custom_lbforaging_envs
import envs.pretrained as pretrained  # noqa

try:
    from .pz_wrapper import PettingZooWrapper  # noqa
except ImportError:
    warnings.warn(
        "PettingZoo is not installed, so these environments will not be available! To install, run `pip install pettingzoo`"
    )

try:
    from .vmas_wrapper import VMASWrapper  # noqa
except ImportError:
    warnings.warn(
        "VMAS is not installed, so these environments will not be available! To install, run `pip install 'vmas[gymnasium]'`"
    )


class GymmaWrapper(MultiAgentEnv):
    def __init__(
        self,
        key,
        time_limit,
        pretrained_wrapper,
        seed,
        common_reward,
        reward_scalarisation,
        neural_reward_context=False,
        **kwargs,
    ):
        if "Foraging" in key:
            register_custom_lbforaging_envs()

        if key == "StageGateMMDP-v0":
            kwargs.setdefault("time_limit", time_limit)
        self._env = gym.make(f"{key}", **kwargs)
        self._env = TimeLimit(self._env, max_episode_steps=time_limit)
        self._env = FlattenObservation(self._env)

        if pretrained_wrapper:
            self._env = getattr(pretrained, pretrained_wrapper)(self._env)

        self.n_agents = self._env.unwrapped.n_agents
        self.episode_limit = time_limit
        self._obs = None
        self._info = None

        self.longest_action_space = max(self._env.action_space, key=lambda x: x.n)
        self.longest_observation_space = max(
            self._env.observation_space, key=lambda x: x.shape
        )

        self._seed = seed
        try:
            self._env.unwrapped.seed(self._seed)
        except:
            self._env.reset(seed=self._seed)

        self.common_reward = common_reward
        if self.common_reward:
            if reward_scalarisation == "sum":
                self.reward_agg_fn = lambda rewards: sum(rewards)
            elif reward_scalarisation == "mean":
                self.reward_agg_fn = lambda rewards: sum(rewards) / len(rewards)
            else:
                raise ValueError(
                    f"Invalid reward_scalarisation: {reward_scalarisation} (only support 'sum' or 'mean')"
                )
        self._is_micro_lbf = key.split(":")[-1] == "Foraging-micro-4x4-2p-1f-coop-v3"
        self._is_lbf = "Foraging" in key
        self.neural_reward_spec = None
        if neural_reward_context:
            from utils.neural_reward_oracles import context_spec
            self.neural_reward_spec = context_spec(self._env.unwrapped)

    def _pad_observation(self, obs):
        return [
            np.pad(
                o,
                (0, self.longest_observation_space.shape[0] - len(o)),
                "constant",
                constant_values=0,
            )
            for o in obs
        ]

    def step(self, actions):
        """Returns obss, reward, terminated, truncated, info"""
        actions = [int(a) for a in actions]
        obs, reward, done, truncated, self._info = self._env.step(actions)
        self._obs = self._pad_observation(obs)

        if self.common_reward and isinstance(reward, Iterable):
            reward = float(self.reward_agg_fn(reward))
        elif not self.common_reward and not isinstance(reward, Iterable):
            warnings.warn(
                "common_reward is False but received scalar reward from the environment, returning reward as is"
            )

        if isinstance(done, Iterable):
            done = all(done)
        if self._is_micro_lbf:
            truncated = bool(truncated and not done)
            self._info["episode_limit"] = truncated
        return self._obs, reward, done, truncated, self._info

    def get_obs(self):
        """Returns all agent observations in a list"""
        return self._obs

    def get_obs_agent(self, agent_id):
        """Returns observation for agent_id"""
        raise self._obs[agent_id]

    def get_obs_size(self):
        """Returns the shape of the observation"""
        return flatdim(self.longest_observation_space)

    def get_state(self):
        return np.concatenate(self._obs, axis=0).astype(np.float32)

    def get_state_size(self):
        """Returns the shape of the state"""
        if hasattr(self._env.unwrapped, "state_size"):
            return self._env.unwrapped.state_size
        return self.n_agents * flatdim(self.longest_observation_space)

    def get_env_info(self):
        env_info = super().get_env_info()
        if self._is_lbf and hasattr(self._env.unwrapped, "field"):
            field_shape = tuple(int(x) for x in self._env.unwrapped.field.shape)
            env_info.update(
                {
                    "lbf_gt_reward_available": True,
                    "lbf_field_shape": field_shape,
                    "lbf_penalty": float(getattr(self._env.unwrapped, "penalty", 0.0)),
                    "lbf_normalize_reward": bool(
                        getattr(self._env.unwrapped, "_normalize_reward", True)
                    ),
                }
            )
        if self.neural_reward_spec:
            env_info['reward_oracle_spec'] = self.neural_reward_spec
            raw = self._env.unwrapped
            env_info['reward_oracle_limit'] = getattr(raw, '_max_episode_steps', getattr(raw, 'max_steps', None))
        return env_info

    def get_reward_oracle_context(self):
        if self.neural_reward_spec is None:
            return None
        from utils.neural_reward_oracles import capture_context
        return capture_context(self._env.unwrapped, self.neural_reward_spec)

    def get_lbf_ground_truth_state(self):
        if not self._is_lbf or not hasattr(self._env.unwrapped, "players"):
            return None

        env = self._env.unwrapped
        positions = np.array([p.position for p in env.players], dtype=np.int32)
        levels = np.array([p.level for p in env.players], dtype=np.int32)
        return {
            "lbf_field": env.field.reshape(-1).astype(np.int32, copy=True),
            "lbf_agent_positions": positions,
            "lbf_agent_levels": levels,
            "lbf_food_spawned": np.array([float(env._food_spawned)], dtype=np.float32),
        }

    def get_avail_actions(self):
        avail_actions = []
        for agent_id in range(self.n_agents):
            avail_agent = self.get_avail_agent_actions(agent_id)
            avail_actions.append(avail_agent)
        return avail_actions

    def get_avail_agent_actions(self, agent_id):
        """Returns the available actions for agent_id"""
        valid = flatdim(self._env.action_space[agent_id]) * [1]
        invalid = [0] * (self.longest_action_space.n - len(valid))
        return valid + invalid

    def get_total_actions(self):
        """Returns the total number of actions an agent could ever take"""
        # TODO: This is only suitable for a discrete 1 dimensional action space for each agent
        return flatdim(self.longest_action_space)

    def reset(self, seed=None, options=None):
        """Returns initial observations and info"""
        obs, info = self._env.reset(seed=seed, options=options)
        self._obs = self._pad_observation(obs)
        return self._obs, info

    def render(self):
        self._env.render()

    def close(self):
        self._env.close()

    def seed(self, seed=None):
        return self._env.unwrapped.seed(seed)

    def save_replay(self):
        pass

    def get_stats(self):
        return {}
