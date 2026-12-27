"""Compare the Cleaner adapters with independent, single-maze Jumanji calls."""

import subprocess
import sys
from contextlib import closing
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from envs import REGISTRY

pytestmark = pytest.mark.skipif(find_spec("jumanji") is None, reason="Optional Jumanji dependency")
FIELDS = ("obs", "state", "avail_actions")
SETTINGS = dict(key="Cleaner-v0", size=10, num_agents=3, seed=42,
                time_limit=None, penalty_per_timestep=0.5)


def test_first_import_preserves_replay_sampling():
    # Only a fresh interpreter exercises JAX's first import reliably.
    script = """
import sys
import numpy as np
from envs import REGISTRY

assert "jax" not in sys.modules and "jumanji" not in sys.modules
np.random.seed(42)
env = REGISTRY["jumanji"](key="Cleaner-v0", seed=42, common_reward=True,
                          reward_scalarisation="sum")
env.close()
expected = np.random.RandomState(42).choice(5000, 32, replace=False)
np.testing.assert_array_equal(np.random.choice(5000, 32, replace=False), expected)
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True,
                   cwd=Path(__file__).parents[1] / "src")


def parallel(batch_size, **overrides):
    from runners.jumanji_backend import JumanjiBackend

    return JumanjiBackend(SimpleNamespace(
        env="jumanji", env_args=SETTINGS | overrides, batch_size_run=batch_size,
        common_reward=True, reward_scalarisation="sum", device="cpu",
    ))


def maze_key(world, episode, seed=42):
    from jax import random

    root = random.key(seed, impl="threefry2x32")
    return random.fold_in(random.fold_in(root, world), episode)


def check_view(actual, native, limit):
    # Construct the Mava channels in NumPy, including multiplicities at shared tiles.
    grid = np.asarray(native.grid)
    locations = np.asarray(native.agents_locations)
    counts = np.zeros_like(grid, dtype=np.float32)
    np.add.at(counts, tuple(locations.T), 1)
    shared = np.stack([grid == 0, grid == 2, counts], axis=-1)
    time = float(native.step_count) / limit
    agents = []
    for position in locations:
        own = np.zeros_like(counts)
        own[tuple(position)] = 1
        agents.append(np.append(np.dstack([shared, own]), time))
    expected = {"obs": agents, "state": np.append(shared, time), "avail_actions": native.action_mask}
    for name in FIELDS:
        np.testing.assert_allclose(actual[name], expected[name], atol=1e-7, rtol=0, err_msg=name)


def check_transition(actual, reward, terminal, cutoff, info, timestep, limit):
    check_view(actual, timestep.observation, limit)
    assert reward == float(timestep.reward), "team reward"
    assert (terminal, cutoff) == (bool(timestep.last()), False)
    if terminal:
        assert float(timestep.discount) == 0
        assert info == pytest.approx({
            "num_dirty_tiles": int(timestep.extras["num_dirty_tiles"]),
            "ratio_dirty_tiles": float(timestep.extras["ratio_dirty_tiles"]),
            "won_episode": int(timestep.extras["num_dirty_tiles"] == 0),
        })


def test_public_cleaner_and_reseed():
    import jax
    import jumanji

    wrapper = REGISTRY["jumanji"](**SETTINGS, common_reward=True, reward_scalarisation="sum")
    rng = np.random.default_rng(14)
    with closing(wrapper) as env, closing(jumanji.make("Cleaner-v0")) as reference:
        reset, step = jax.jit(reference.reset), jax.jit(reference.step)
        assert env.get_env_info() == dict(
            n_agents=3, n_actions=4, state_shape=301, obs_shape=401, episode_limit=100,
        )
        for seed, episode in [(42, 0), (42, 1), (42, 0), (46, 0)]:
            state, ts = reset(maze_key(0, episode, seed))
            obs, _ = env.reset(seed=seed if episode == 0 else None)
            check_view(dict(obs=obs, state=env.get_state(), avail_actions=env.get_avail_actions()),
                       ts.observation, 100)
            while not ts.last():
                actions = np.array([rng.choice(np.flatnonzero(mask))
                                    for mask in np.asarray(ts.observation.action_mask)], np.int32)
                state, ts = step(state, actions)
                obs, reward, terminal, cutoff, info = env.step(actions)
                actual = dict(obs=obs, state=env.get_state(), avail_actions=env.get_avail_actions())
                check_transition(actual, reward, terminal, cutoff, info, ts, 100)
                np.testing.assert_array_equal(env.get_obs(), obs)
                np.testing.assert_array_equal(env.get_obs_agent(1), obs[1])
                np.testing.assert_array_equal(env.get_avail_agent_actions(1), ts.observation.action_mask[1])
            assert int(state.step_count) == 100 and info["num_dirty_tiles"] > 0


@pytest.mark.parametrize("size,agents,limit", [(10, 3, 100), (10, 10, 100), (5, 4, 12)])
def test_independent_maze_streams_and_negative_controls(size, agents, limit):
    import jax
    import jumanji
    from jumanji.environments.routing.cleaner.generator import RandomGenerator

    wrapper = parallel(3, size=size, num_agents=agents, time_limit=limit)
    reference = jumanji.make("Cleaner-v0", generator=RandomGenerator(size, size, agents),
                             time_limit=limit)
    with closing(wrapper) as batch, closing(reference) as ref:
        reset, step = jax.jit(ref.reset), jax.jit(ref.step)
        before = torch.get_rng_state(), np.random.get_state()
        for episode in range(2):
            rows = batch.reset(FIELDS)
            states = []
            for world in range(3):
                state, ts = reset(maze_key(world, episode))
                states.append(state)
                check_view({k: rows[k][world] for k in FIELDS}, ts.observation, limit)
            assert rows["state"].unique(dim=0).size(0) == 3
            # End the middle world with an invalid action and keep stepping
            # the other two. Agents in each world share a tile throughout.
            active = [0, 1, 2]
            for t in range(4):
                actions = rows["avail_actions"].long().argmax(-1)
                if t == 0:
                    actions[1, 0] = 0  # Up from the top row.
                elif t == 1:
                    actions = actions[active]  # Drop the completed row's final observation.
                result = batch.step(active, actions, FIELDS)
                rows = result.observations
                for pos, world in enumerate(active):
                    states[world], ts = step(states[world], actions[pos].numpy().astype(np.int32))
                    view = {k: rows[k][pos] for k in FIELDS}
                    check_transition(view, result.rewards[pos], result.terminated[pos],
                                     result.truncated[pos], result.infos[pos], ts, limit)
                active = [0, 2]
        assert torch.equal(torch.get_rng_state(), before[0])
        np.testing.assert_equal(np.random.get_state(), before[1])

        # Recheck the final world with the scalar duplicated once per agent.
        with pytest.raises(AssertionError, match="team reward"):
            check_transition(view, agents * result.rewards[-1], False, False, {}, ts, limit)
        # Swap occupancy and self, unmask walls, or substitute another world's state.
        swapped = view["obs"].clone()
        swapped[:, :-1] = swapped[:, :-1].reshape(agents, -1, 4)[:, :, [0, 1, 3, 2]].flatten(1)
        faults = dict(obs=swapped, avail_actions=torch.ones_like(view["avail_actions"]),
                      state=rows["state"][0])
        for name, corrupted in faults.items():
            with pytest.raises(AssertionError, match=name):
                check_view({**view, name: corrupted}, ts.observation, limit)


def test_staggered_endings_and_frozen_rows():
    # All 2x2 instances have a clean start, two dirty neighbors and a wall.
    # Worlds 1 and 3 end early by success and an invalid action, respectively.
    with closing(parallel(4, size=2, num_agents=2, time_limit=3, penalty_per_timestep=0.25)) as batch:
        batch.reset(FIELDS)
        first = batch.step([0, 1, 2, 3], torch.tensor([[1, 1], [1, 2], [2, 2], [0, 2]]), FIELDS)
        assert first.rewards == [0.75, 1.75, 0.75, 0.75]
        assert first.terminated == [False, True, False, True]
        assert not any(first.truncated)
        assert first.infos[1]["won_episode"] and not first.infos[3]["won_episode"]
        frozen = batch._batch.state
        revisit = batch.step([0, 2], torch.tensor([[3, 3], [0, 0]]), FIELDS)
        assert revisit.rewards == [-0.25, -0.25]
        assert not any(revisit.terminated) and not any(revisit.truncated)
        # On the deadline only world 0 cleans its last tile. Both are terminal.
        final = batch.step([0, 2], torch.tensor([[2, 2], [2, 2]]), FIELDS)
        assert final.rewards == [0.75, -0.25]
        assert final.terminated == [True, True] and not any(final.truncated)
        assert [info["num_dirty_tiles"] for info in final.infos] == [0, 1]
        assert [info["won_episode"] for info in final.infos] == [True, False]
        for field in ("grid", "agents_locations", "action_mask", "step_count"):
            old = np.asarray(getattr(frozen, field))[[1, 3]]
            new = np.asarray(getattr(batch._batch.state, field))[[1, 3]]
            np.testing.assert_array_equal(new, old)


@pytest.mark.parametrize("invalid", [
    {"key": "Connector-v2"}, {"size": 1}, {"time_limit": 0}, {"num_agents": 0},
    {"common_reward": False}, {"time_limit": 2.5}, {"penalty_per_timestep": np.nan},
])
def test_invalid_cleaner_settings(invalid):
    args = dict(**SETTINGS, common_reward=True, reward_scalarisation="sum")
    with pytest.raises(ValueError):
        REGISTRY["jumanji"](**(args | invalid))
