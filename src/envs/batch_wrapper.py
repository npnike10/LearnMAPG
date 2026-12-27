"""Single-world EPyMARL interface for batches with native terminal signals."""

from .multiagentenv import MultiAgentEnv


class BatchWrapper(MultiAgentEnv):
    def __init__(self, batch):
        self._batch = batch
        self.n_agents = self._batch.env_info["n_agents"]
        self.episode_limit = self._batch.env_info["episode_limit"]

    def seed(self, seed):
        self._batch.seed(seed)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.seed(seed)
        self._data = self._batch.reset()
        return self.get_obs(), {}

    def step(self, actions):
        joint = actions.tolist() if hasattr(actions, "tolist") else list(actions)
        self._data, rewards, terminated, infos = self._batch.step([0], [joint])
        return self.get_obs(), rewards[0], terminated[0], False, infos[0]

    def get_obs(self):
        return self._data["obs"][0]

    def get_obs_agent(self, agent_id):
        return self.get_obs()[agent_id]

    def get_obs_size(self):
        return self._batch.env_info["obs_shape"]

    def get_state(self):
        return self._data["state"][0]

    def get_state_size(self):
        return self._batch.env_info["state_shape"]

    def get_avail_actions(self):
        return self._data["avail_actions"][0]

    def get_avail_agent_actions(self, agent_id):
        return self.get_avail_actions()[agent_id]

    def get_total_actions(self):
        return self._batch.env_info["n_actions"]

    def render(self):
        return self._batch.render()

    def close(self):
        self._batch.close()

    def save_replay(self):
        pass
