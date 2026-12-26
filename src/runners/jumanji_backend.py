"""One native Jumanji batch for ParallelRunner."""

import torch

from envs.jumanji_wrapper import CleanerBatch
from .env_execution import EnvStep


class JumanjiBackend:
    def __init__(self, args):
        self.device = args.device
        self.batch_size = args.batch_size_run
        self._batch = CleanerBatch(
            self.batch_size, **args.env_args, common_reward=args.common_reward,
            reward_scalarisation=args.reward_scalarisation,
        )
        self.env_info = self._batch.env_info

    def _observations(self, data, fields):
        return {key: torch.tensor(data[key], device=self.device) for key in fields}

    def reset(self, fields):
        if set(fields) != {"state", "obs", "avail_actions"}:
            raise ValueError(f"Unsupported Jumanji observation fields: {fields}")
        return self._observations(self._batch.reset(), fields)

    def step(self, active, actions, fields):
        data, rewards, terminated, infos = self._batch.step(active, actions.cpu().numpy())
        return EnvStep(
            self._observations(data, fields), rewards, terminated, [False] * len(active), infos,
        )

    def render(self):
        return self._batch.render()

    def close(self):
        self._batch.close()

    def save_replay(self):
        pass

    def get_stats(self):
        return [{} for _ in range(self.batch_size)]
