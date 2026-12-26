"""Jumanji Cleaner on CPU, shared by the episode and parallel runners."""

import os

import numpy as np

from .multiagentenv import MultiAgentEnv

# This module is loaded only for Jumanji. Keep CUDA available to PyTorch.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
# EPyMARL seeds NumPy before constructing the environment. The first JAX
# import draws from that stream, which is also used for replay sampling.
_numpy_state = np.random.get_state()
try:
    import jax
    import jax.numpy as jnp
    import jumanji
    from jumanji.environments.routing.cleaner.constants import DIRTY, WALL
    from jumanji.environments.routing.cleaner.generator import RandomGenerator
    from jumanji.wrappers import VmapWrapper
except ImportError as exc:
    raise ImportError("Install Cleaner with pip install -r requirements-jumanji.txt") from exc
finally:
    np.random.set_state(_numpy_state)
    del _numpy_state


def _encode(observation, time_limit):
    """Mava's spatial channels in row-major order, plus normalized elapsed time."""
    grid = observation.grid
    locations = observation.agents_locations
    n = locations.shape[0]
    own = jnp.zeros((n, *grid.shape), dtype=jnp.float32)
    own = own.at[jnp.arange(n), locations[:, 0], locations[:, 1]].set(1)
    # Multiple agents can share a tile, including the starting tile.
    shared = jnp.stack((grid == DIRTY, grid == WALL, own.sum(axis=0)), axis=-1)
    views = jnp.concatenate((jnp.broadcast_to(shared, (n, *shared.shape)), own[..., None]), axis=-1)
    elapsed = observation.step_count.astype(jnp.float32) / time_limit
    return {
        "state": jnp.concatenate((shared.ravel(), elapsed[None])),
        "obs": jnp.concatenate((views.reshape(n, -1), jnp.full((n, 1), elapsed)), axis=1),
        "avail_actions": observation.action_mask.astype(jnp.int32),
    }


def _compile(env, batch_size):
    encode = jax.vmap(_encode, in_axes=(0, None))

    @jax.jit
    def reset(root, episode):
        def world_key(row):
            return jax.random.fold_in(jax.random.fold_in(root, row), episode)

        state, timestep = env.reset(jax.vmap(world_key)(jnp.arange(batch_size)))
        return state, encode(timestep.observation, env.time_limit)

    @jax.jit
    def step(state, actions, active):
        successor, timestep = env.step(state, actions)
        # Keep a fixed compiled shape. Finished worlds retain their final state,
        # including when rendering. Only active outputs reach the runner.
        select = jax.vmap(jnp.where)
        successor = jax.tree.map(lambda new, old: select(active, new, old), successor, state)
        return (
            successor, encode(timestep.observation, env.time_limit),
            timestep.reward, timestep.last(), timestep.extras,
        )

    return reset, step


class CleanerBatch:
    """Run one or more independent mazes without automatically resetting on LAST."""

    def __init__(
        self, batch_size, *, key, seed, common_reward, reward_scalarisation,
        size=10, num_agents=3, time_limit=None, penalty_per_timestep=0.5,
    ):
        if key != "Cleaner-v0":
            raise ValueError("Only Jumanji Cleaner-v0 is supported")
        if not common_reward:
            raise ValueError("Cleaner has one team reward and requires common_reward=True")
        if not isinstance(size, int) or size < 2:
            raise ValueError("Cleaner requires a square grid with integer size >= 2")
        if not isinstance(num_agents, int) or num_agents < 1:
            raise ValueError("num_agents must be a positive integer")
        if time_limit is not None and (not isinstance(time_limit, int) or time_limit < 1):
            raise ValueError("time_limit must be a positive integer or null")
        if not np.isfinite(penalty_per_timestep):
            raise ValueError("penalty_per_timestep must be finite")
        if jax.default_backend() != "cpu":
            raise ValueError("Set JAX_PLATFORMS=cpu before starting Cleaner")

        self.batch_size = batch_size
        self.rows = list(range(batch_size))
        self.env = VmapWrapper(jumanji.make(
            key, generator=RandomGenerator(size, size, num_agents),
            time_limit=time_limit, penalty_per_timestep=penalty_per_timestep,
        ))
        self.env_info = {
            "n_agents": num_agents, "n_actions": 4, "episode_limit": self.env.time_limit,
            "obs_shape": 4 * size**2 + 1, "state_shape": 3 * size**2 + 1,
        }
        self._reset, self._step = _compile(self.env, batch_size)
        self.seed(seed)

    def seed(self, seed):
        self.root = jax.random.key(seed, impl="threefry2x32")
        self.episode = 0

    def reset(self):
        self.state, observations = self._reset(self.root, self.episode)
        self.episode += 1
        return {k: np.asarray(v) for k, v in observations.items()}

    def step(self, active, actions):
        rows = slice(None) if active == self.rows else active
        mask = np.zeros(self.batch_size, dtype=bool)
        mask[rows] = True
        joint = np.zeros((self.batch_size, self.env.num_agents), dtype=np.int32)
        joint[rows] = actions
        self.state, observations, rewards, done, extras = self._step(self.state, joint, mask)
        observations = {k: np.asarray(v)[rows] for k, v in observations.items()}
        # The native time limit, completion and invalid moves all produce LAST
        # with zero discount. The simulator already returns one team scalar.
        terminated = np.asarray(done)[rows].tolist()
        infos = [{} for _ in active]
        if any(terminated):
            metrics = {k: np.asarray(v)[rows] for k, v in extras.items()}
            for i, ended in enumerate(terminated):
                if ended:
                    infos[i] = {k: v[i].item() for k, v in metrics.items()}
                    infos[i]["won_episode"] = infos[i]["num_dirty_tiles"] == 0
        return observations, np.asarray(rewards)[rows].tolist(), terminated, infos

    def render(self):
        return self.env.render(self.state)

    def close(self):
        self.env.close()


class JumanjiWrapper(MultiAgentEnv):
    def __init__(self, **kwargs):
        self._batch = CleanerBatch(1, **kwargs)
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
