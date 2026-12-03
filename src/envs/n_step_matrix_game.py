from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

N_STEP_MATRIX_GAME_ID = "NStepMatrixGame-v0"


class NStepMatrixGame(gym.Env):
    """A sequential multi-agent matrix game for EPyMARL."""

    metadata = {"render_modes": []}

    def __init__(self, args: Optional[Any] = None) -> None:
        super().__init__()
        self.n_agents = 16
        self.num_agent = self.n_agents
        self.max_step = self.n_agents
        self.action_dim = self.n_agents
        self.steps = 0

        self.observation_space = spaces.Tuple(
            tuple(
                spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.max_step,),
                    dtype=np.float32,
                )
                for _ in range(self.n_agents)
            )
        )
        self.action_space = spaces.Tuple(
            tuple(spaces.Discrete(self.action_dim) for _ in range(self.n_agents))
        )

    def seed(self, seed: Optional[int] = None) -> int:
        """Seed the Gymnasium RNG and return the requested seed."""
        super().reset(seed=seed)
        return 0 if seed is None else seed

    def observation(self) -> tuple[np.ndarray, ...]:
        """Return the current one-hot timestep observation for every agent."""
        obs = np.zeros(self.max_step, dtype=np.float32)
        if self.steps < self.max_step:
            obs[self.steps] = 1.0
        return tuple(obs.copy() for _ in range(self.n_agents))

    def _normalize_actions(self, action: np.ndarray) -> np.ndarray:
        actions = np.asarray(action)
        if actions.shape == (self.n_agents, 1):
            actions = actions[:, 0]
        if actions.shape != (self.n_agents,):
            raise ValueError(
                f"Expected one action per agent with shape ({self.n_agents},), "
                f"got {actions.shape}"
            )
        if not np.issubdtype(actions.dtype, np.integer):
            if not np.all(np.equal(actions, actions.astype(int))):
                raise ValueError("Matrix game actions must be integer-valued")
            actions = actions.astype(int)
        if np.any(actions < 0) or np.any(actions >= self.action_dim):
            raise ValueError(f"Matrix game actions must be in [0, {self.action_dim})")
        return actions

    def step(
        self, action: np.ndarray
    ) -> tuple[tuple[np.ndarray, ...], list[float], bool, bool, dict[str, Any]]:
        """Advance one sequential game step using one integer action per agent."""
        actions = self._normalize_actions(action)
        rewards = self.reward(actions)
        self.steps += 1
        return self.observation(), rewards, self.done(), False, {}

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> tuple[tuple[np.ndarray, ...], dict[str, Any]]:
        """Reset the game and return observations plus Gymnasium info."""
        super().reset(seed=seed)
        self.steps = 0
        return self.observation(), {}

    def reward(self, action: np.ndarray) -> list[float]:
        """Return the current agent's reward for every agent."""
        current_agent_action = int(action[self.steps % self.n_agents])
        reward = (current_agent_action - (self.action_dim - 1) / 2.0) * np.power(
            -1, self.steps
        )
        return [float(reward) for _ in range(self.n_agents)]

    def done(self) -> bool:
        """Return whether the natural n-step episode has ended."""
        return self.steps >= self.max_step

    def render(self) -> None:
        return None


def register_n_step_matrix_game() -> None:
    """Register the local matrix game without replacing existing environments."""
    if N_STEP_MATRIX_GAME_ID not in gym.registry:
        gym.register(
            id=N_STEP_MATRIX_GAME_ID,
            entry_point="envs.n_step_matrix_game:NStepMatrixGame",
            disable_env_checker=True,
        )
