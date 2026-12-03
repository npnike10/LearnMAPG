from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

STAGE_GATE_MMDP_ID = "StageGateMMDP-v0"


class StageGateMMDP(gym.Env):
    """A sequential stage-gate multi-agent matrix game (MMDP) for EPyMARL.

    Environment Specs:
    - State Space S = {0, 1, ..., N-1, N}, where N is the terminal goal state.
    - Action Space A_i = {0, 1, ..., N-1} for each of the N agents.
    - Active Agent: At state s, agent s is responsible for advancing the team.
    - Transitions:
        - Advance (s -> s + 1) if active agent chooses action == s
        - Stall   (s -> s)     if active agent chooses any action other than s
    - Rewards: Shared reward of +1.0 is awarded only when transitioning from
      state N-1 to terminal state N (when agent N-1 chooses action N-1).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        args: Optional[Any] = None,
        n_agents: int = 16,
        time_limit: int = 50,
    ) -> None:
        """Initialize the stage-gate MMDP.

        Parameters
        ----------
        args : Any, optional
            Unused compatibility argument accepted by Gymnasium callers.
        n_agents : int
            Number of agents and non-terminal stages.
        time_limit : int
            Maximum number of environment steps before truncation.
        """
        super().__init__()
        if n_agents < 1:
            raise ValueError(f"n_agents must be positive, got {n_agents}")
        if time_limit < 1:
            raise ValueError(f"time_limit must be positive, got {time_limit}")

        self.n_agents = n_agents
        self.num_agent = n_agents
        self.num_stages = n_agents
        self.action_dim = self.n_agents
        self.time_limit = time_limit

        self.state = 0
        self.steps = 0

        self.obs_dim = self.num_stages + 1

        self.observation_space = spaces.Tuple(
            tuple(
                spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.obs_dim,),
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
        """Return the one-hot global stage observation for every agent."""
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        obs[self.state] = 1.0
        return tuple(obs.copy() for _ in range(self.n_agents))

    def _normalize_actions(self, action: np.ndarray) -> np.ndarray:
        """Validate and flatten one integer action per agent."""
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
        """Advance one environment step using one integer action per agent.

        The active agent is the agent indexed by the current stage. An exact
        action advances the stage; every other valid action stalls it.
        """
        actions = self._normalize_actions(action)

        rewards = self.reward(actions)

        if self.state < self.num_stages:
            active_action = int(actions[self.state])
            if active_action == self.state:
                self.state += 1

        self.steps += 1

        terminated = self.done()
        truncated = self.steps >= self.time_limit and not terminated

        # Legacy EPyMARL runners merge the flags and consult episode_limit.
        # Use our internal flag so a goal at the outer TimeLimit still wins.
        return self.observation(), rewards, terminated, truncated, {"episode_limit": truncated}

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> tuple[tuple[np.ndarray, ...], dict[str, Any]]:
        """Reset to stage zero and return observations plus Gymnasium info."""
        super().reset(seed=seed)
        self.state = 0
        self.steps = 0
        return self.observation(), {}

    def reward(self, action: np.ndarray) -> list[float]:
        """Return the shared reward for every agent.

        The reward is one only for the action that advances the final
        non-terminal stage; all other state/action pairs receive zero.
        """
        if self.state == self.num_stages - 1:
            active_action = int(action[self.state])
            if active_action == self.num_stages - 1:
                return [1.0 for _ in range(self.n_agents)]
        return [0.0 for _ in range(self.n_agents)]

    def done(self) -> bool:
        """Return whether the team reached terminal stage ``n_agents``."""
        return self.state >= self.num_stages

    def render(self) -> None:
        return None


def register_stage_gate_mmdp() -> None:
    """Register the local environment without replacing existing environments."""
    if STAGE_GATE_MMDP_ID not in gym.registry:
        gym.register(
            id=STAGE_GATE_MMDP_ID,
            entry_point="envs.stage_gate_mmdp:StageGateMMDP",
            disable_env_checker=True,
        )
