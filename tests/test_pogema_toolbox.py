"""Native parity checks for POGEMA Lifelong Random, with no learner updates."""

import sys
from contextlib import closing

import numpy as np
import pytest

from envs.pogema_wrapper import PogemaWrapper

pogema = pytest.importorskip("pogema", minversion="2.0.0a0")


@pytest.fixture
def generator():
    return pytest.importorskip("pogema_toolbox.generators.random_generator").generate_map


def settings(n):
    return dict(key="lifelong", map_generator="toolbox_random", time_limit=256,
                size=21, density=0.2, num_agents=n, obs_radius=5, observation_type="POMAPF",
                on_target="restart", collision_system="soft")


def reference(generator, seed, n):
    grid = generator(dict(width=21, height=21, obstacle_density=0.2, seed=seed))
    assert grid.count("#") == 88
    return pogema.pogema_v0(pogema.GridConfig(
        map=grid, seed=seed, num_agents=n, on_target="restart", collision_system="soft",
        observation_type="POMAPF", obs_radius=5, max_episode_steps=256, integration=None,
    ))


def check_state(env, native, obs):
    local = np.asarray([
        np.concatenate([np.ravel(row[k]) for k in ("obstacles", "agents", "xy", "target_xy")])
        for row in obs
    ], dtype=np.float32)
    np.testing.assert_array_equal(env.get_obs(), local, strict=True)
    np.testing.assert_array_equal(env.get_state(), native.get_state().astype(np.float32), strict=True)
    np.testing.assert_array_equal(env.get_avail_actions(), np.ones((env.n_agents, 5)))


@pytest.mark.parametrize("n", [8, 16, 32])
def test_lifelong_rollout_matches_toolbox_and_native_pogema(generator, n):
    wrapper = PogemaWrapper(**settings(n), seed=43, common_reward=True, reward_scalarisation="sum")
    with closing(wrapper) as env, closing(reference(generator, 43, n)) as native:
        assert env.get_obs_size() == 246 and env.get_state_size() == 31**2 + 4 * n
        assert env.get_total_actions() == 5 and env.episode_limit == 256
        env.reset()
        obs, _ = native.reset(seed=43)
        check_state(env, native, obs)
        rng = np.random.default_rng(42)
        deliveries = 0
        collisions = 0
        for t in range(256):
            goals = np.array(native.unwrapped.get_targets_xy())
            sampled = rng.integers(0, 5, n)
            proposed = sampled.copy()
            resolved = sampled.tolist()
            obs, rewards, term, trunc, infos = native.step(resolved)
            _, team, terminal, cutoff, stats = env.step(proposed)
            collisions += np.count_nonzero(sampled != resolved)
            np.testing.assert_array_equal(proposed, sampled)
            check_state(env, native, obs)
            delivered = (goals == native.unwrapped.get_agents_xy()).all(axis=1)
            np.testing.assert_array_equal(rewards, delivered)
            assert team == sum(rewards)
            deliveries += team
            assert (terminal, cutoff) == (all(term), all(trunc)) == (False, t == 255)
            if not cutoff:
                assert stats == {}

        assert collisions > 0 and deliveries > 0
        assert infos[0]["metrics"]["avg_throughput"] == deliveries / 256
        assert stats == {"pogema_avg_throughput": deliveries / 256,
                         "pogema_deliveries_per_agent": deliveries / n}
        env.reset()
        for _ in range(256):
            _, _, _, _, stats = env.step([0] * n)
        assert stats["pogema_deliveries_per_agent"] == 0


def test_fresh_maps_and_reproducible_explicit_scenarios(generator):
    wrapper = PogemaWrapper(**settings(8), seed=42, common_reward=True, reward_scalarisation="sum")
    with closing(wrapper) as env:
        grids = set()
        for seed in (0, 1_000_000, 2**32 + 42, 0):
            with closing(reference(generator, seed, 8)) as native:
                obs, _ = native.reset(seed=seed)
                env.reset(seed=seed)
                check_state(env, native, obs)
                assert (env._env.unwrapped.get_lifelong_targets_xy()
                        == native.unwrapped.get_lifelong_targets_xy())
                grids.add(env.get_state()[-31**2:].tobytes())
        assert len(grids) == 3
        env.reset()
        following = env.get_state()
        assert following[-31**2:].tobytes() not in grids
        env.reset(seed=0)
        env.reset()
        np.testing.assert_array_equal(env.get_state(), following)


@pytest.mark.parametrize("invalid", [
    {"map": "...\n..."}, {"agents_xy": [[0, 0]]}, {"targets_xy": [[[0, 0], [1, 1]]]},
    {"possible_agents_xy": [[0, 0]]}, {"possible_targets_xy": [[1, 1]]},
    {"on_target": "finish"}, {"map_generator": "typo"}, {"density": 1.0},
])
def test_invalid_generated_tasks_fail_before_reset(invalid):
    with pytest.raises(ValueError):
        PogemaWrapper.validate_config(**{**settings(8), **invalid})


def test_toolbox_is_optional_for_existing_tasks(monkeypatch):
    monkeypatch.setitem(sys.modules, "pogema_toolbox.generators.random_generator", None)
    with pytest.raises(ImportError, match="requirements-pogema-toolbox.txt"):
        PogemaWrapper.validate_config(**settings(8))
    PogemaWrapper.validate_config(key="random", time_limit=128)
