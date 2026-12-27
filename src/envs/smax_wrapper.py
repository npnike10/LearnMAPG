"""Native JaxMARL SMAX against the heuristic enemy, on CPU."""

import os

import numpy as np

from .batch_wrapper import BatchWrapper

# Keep CUDA available to PyTorch and preserve EPyMARL's replay sampling stream.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
_numpy_state = np.random.get_state()
try:
    import jax
    import jax.numpy as jnp
    from jaxmarl.environments.smax import HeuristicEnemySMAX, map_name_to_scenario
except ImportError as exc:
    raise ImportError("Install SMAX with pip install -r requirements-smax.txt") from exc
finally:
    np.random.set_state(_numpy_state)
    del _numpy_state


def _make_env(map_name, **params):
    try:
        scenario = map_name_to_scenario(map_name)
    except KeyError as exc:
        raise ValueError(f"Unknown SMAX map_name: {map_name!r}") from exc

    for key in ("scenario", "num_allies", "num_enemies", "smacv2_position_generation",
                "smacv2_unit_type_generation"):
        if key in params:
            raise ValueError(f"SMAX map_name already determines {key}")
    if params.get("action_type", "discrete") != "discrete":
        raise ValueError("SMAX requires discrete actions in EPyMARL")
    if params.get("attack_mode", "closest") not in ("closest", "random"):
        raise ValueError("SMAX attack_mode must be closest or random")
    for key in ("max_steps", "world_steps_per_env_step"):
        if key in params and (type(params[key]) is not int or params[key] <= 0):
            raise ValueError(f"{key} must be a positive integer")
    for key in ("map_width", "map_height", "time_per_step"):
        if key in params and (not np.isfinite(params[key]) or params[key] <= 0):
            raise ValueError(f"{key} must be positive and finite")

    # Both branches of the native JAX bonus calculation must be floats.
    if "won_battle_bonus" in params:
        params["won_battle_bonus"] = float(params["won_battle_bonus"])

    # Sacred supplies lists for overrides. JaxMARL indexes numeric tables with
    # traced unit IDs, so retain the native arrays unless explicitly overridden.
    for key in list(params):
        if key.startswith("unit_type_"):
            if params[key] is None:
                del params[key]
            elif key not in ("unit_type_names", "unit_type_shorthands"):
                params[key] = jnp.asarray(params[key], dtype=jnp.float32)
    env = HeuristicEnemySMAX(scenario=scenario, **params)
    # JAX can silently clip out-of-range indices. Check effective tables,
    # including native defaults when the list of unit names is overridden.
    if not scenario.smacv2_unit_type_generation and int(np.max(scenario.unit_types)) >= env.unit_type_bits:
        raise ValueError(f"unit_type_names omits a unit in {map_name}")
    for key in ("shorthands", "velocities", "attacks", "attack_ranges", "sight_ranges",
                "radiuses", "health", "weapon_cooldowns"):
        table = getattr(env, f"unit_type_{key}")
        if np.shape(table) != (env.unit_type_bits,):
            raise ValueError(f"unit_type_{key} requires one entry for each unit type")
    return env


def _compile(env):
    # JAX sorts dictionary keys lexicographically (ally_10 before ally_2).
    # Use simulator order throughout, including for the submitted actions.
    agents = env.agents

    def encode(obs, state):
        masks = env.get_avail_actions(state)
        return {
            "obs": jnp.stack([obs[a] for a in agents]),
            "state": obs["world_state"],
            "avail_actions": jnp.stack([masks[a] for a in agents]).astype(jnp.int32),
        }

    def reset(root, episode, row):
        key = jax.random.fold_in(jax.random.fold_in(root, row), episode)
        reset_key, stream = jax.random.split(key)
        obs, state = env.reset(reset_key)
        return state, stream, encode(obs, state)

    def step(state, stream, actions, active):
        next_stream, key = jax.random.split(stream)
        # Match MultiAgentEnv.step's subkey, but keep the actual final state
        # and observations instead of auto-resetting completed battles.
        step_key, _ = jax.random.split(key)
        joint = {agent: actions[i] for i, agent in enumerate(agents)}
        obs, successor, rewards, dones, _ = env.step_env(step_key, state, joint)
        alive = successor.state.unit_alive
        won = jnp.any(alive[:env.num_allies]) & ~jnp.any(alive[env.num_allies:])
        # Fixed-width JIT inputs. Freeze the entire state, including enemy
        # policy memory and the random stream, when other worlds keep playing.
        successor, next_stream = jax.tree.map(
            lambda new, old: jnp.where(active, new, old),
            (successor, next_stream), (state, stream),
        )
        # Every ally receives the same scalar, even after dying.
        return (successor, next_stream, encode(obs, successor), rewards[agents[0]],
                dones["__all__"], won)

    return jax.jit(jax.vmap(reset, in_axes=(None, None, 0))), jax.jit(jax.vmap(step))


class SMAXBatch:
    """One fixed-width batch of independent SMAX battles."""

    def __init__(self, batch_size, *, map_name, seed, common_reward, reward_scalarisation,
                 **params):
        if not common_reward:
            raise ValueError("SMAX has one team reward and requires common_reward=True")
        if jax.default_backend() != "cpu":
            raise ValueError("Set JAX_PLATFORMS=cpu before starting SMAX")

        self.batch_size = batch_size
        self.rows = list(range(batch_size))
        self.env = env = _make_env(map_name, **params)
        agent = env.agents[0]
        self.env_info = {
            "n_agents": env.num_allies, "n_actions": env.action_space(agent).n,
            "episode_limit": env.max_steps, "obs_shape": env.observation_space(agent).shape[0],
            "state_shape": env.state_size,
        }
        self._reset, self._step = _compile(env)
        self.seed(seed)

    def seed(self, seed):
        self.root = jax.random.key(seed, impl="threefry2x32")
        self.episode = 0

    def reset(self):
        self.state, self.keys, data = self._reset(
            self.root, self.episode, np.arange(self.batch_size, dtype=np.int32),
        )
        self.episode += 1
        return {k: np.asarray(v) for k, v in data.items()}

    def step(self, active, actions):
        rows = slice(None) if active == self.rows else active
        mask = np.zeros(self.batch_size, dtype=bool)
        mask[rows] = True
        joint = np.full((self.batch_size, self.env.num_allies),
                        self.env.num_movement_actions - 1, dtype=np.int32)
        joint[rows] = actions
        self.state, self.keys, data, rewards, done, won = self._step(
            self.state, self.keys, joint, mask,
        )
        observations = {k: np.asarray(v)[rows] for k, v in data.items()}
        # SMAX includes its battle deadline in __all__. It is terminal.
        terminated = np.asarray(done)[rows].tolist()
        wins = np.asarray(won)[rows].tolist()
        infos = [{"battle_won": win} if end else {} for end, win in zip(terminated, wins)]
        return observations, np.asarray(rewards)[rows].tolist(), terminated, infos

    def render(self):
        import matplotlib.pyplot as plt

        state = jax.tree.map(lambda x: x[0], self.state.state)
        actions = dict(zip(self.env.all_agents, state.prev_attack_actions))
        if not hasattr(self, "_figure"):
            self._figure, self._axes = plt.subplots(figsize=(6, 6))
        self._axes.clear()
        self.env.init_render(self._axes, (None, state, actions), 0, int(state.step))
        self._figure.canvas.draw_idle()
        plt.pause(0.001)

    def close(self):
        if hasattr(self, "_figure"):
            import matplotlib.pyplot as plt
            plt.close(self._figure)
            del self._figure


class SMAXWrapper(BatchWrapper):
    def __init__(self, **kwargs):
        super().__init__(SMAXBatch(1, **kwargs))
