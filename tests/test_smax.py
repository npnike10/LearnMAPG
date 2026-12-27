"""Compare the EPyMARL adapter with independent, single-battle JaxMARL calls."""

import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from envs import REGISTRY

pytestmark = pytest.mark.skipif(find_spec("jaxmarl") is None, reason="SMAX is optional")
DEFAULTS = yaml.safe_load(
    (Path(__file__).parents[1] / "src/config/envs/smax.yaml").read_text()
)["env_args"]
SETTINGS = dict(DEFAULTS, seed=42, common_reward=True, reward_scalarisation="sum")
TRAJECTORIES = ("3m", "2s3z", "5m_vs_6m", "smacv2_5_units", "27m_vs_30m")


def test_optional_import_preserves_replay_sampling():
    script = """
import sys
import numpy as np
from envs import REGISTRY
assert 'jax' not in sys.modules and 'jaxmarl' not in sys.modules
np.random.seed(42)
env = REGISTRY['smax'](map_name='3m', seed=42, common_reward=True, reward_scalarisation='sum')
env.close()
expected = np.random.RandomState(42).choice(5000, 32, replace=False)
np.testing.assert_array_equal(np.random.choice(5000, 32, replace=False), expected)
"""
    subprocess.run([sys.executable, "-B", "-c", script], check=True,
                   cwd=Path(__file__).parents[1] / "src")


def test_all_remaining_native_scenarios():
    from jaxmarl.environments.smax.smax_env import MAP_NAME_TO_SCENARIO

    for name, scenario in MAP_NAME_TO_SCENARIO.items():
        if name in TRAJECTORIES:
            continue
        env = REGISTRY["smax"](**dict(SETTINGS, map_name=name))
        n, m = scenario.num_allies, scenario.num_enemies
        obs, _ = env.reset()
        assert env.n_agents == n and env.episode_limit == 100
        assert obs.shape == (n, env.get_obs_size())
        assert env.get_state().shape == (env.get_state_size(),)
        assert env.get_avail_actions().shape == (n, env.get_total_actions())
        assert env.get_total_actions() == m + 5
        np.testing.assert_array_equal(env.get_avail_agent_actions(0), env.get_avail_actions()[0])
        result, _, _, cutoff, _ = env.step(torch.full((n,), 4))
        assert not cutoff and result.shape == obs.shape
        np.testing.assert_array_equal(env.get_obs_agent(0), result[0])
        env.close()


def world_keys(row, episode=0, seed=42):
    from jax import random

    root = random.key(seed, impl="threefry2x32")
    return random.split(random.fold_in(random.fold_in(root, row), episode))


def compare_view(actual, obs, masks, agents):
    # Make ordering observable even for 27 allies and 30 possible attack targets.
    np.testing.assert_array_equal(actual["avail_actions"], [masks[a] for a in agents])
    np.testing.assert_allclose(actual["obs"], [obs[a] for a in agents], atol=2e-6, rtol=1e-6)
    np.testing.assert_allclose(actual["state"], obs["world_state"], atol=2e-6, rtol=1e-6)


@pytest.mark.parametrize("name", TRAJECTORIES)
def test_native_trajectories(name):
    import jax
    from jaxmarl.environments.smax import HeuristicEnemySMAX, map_name_to_scenario
    from envs.smax_wrapper import SMAXBatch

    batch = SMAXBatch(2, **dict(SETTINGS, map_name=name))
    ref = HeuristicEnemySMAX(scenario=map_name_to_scenario(name))
    assert batch.env_info == dict(
        n_agents=len(ref.agents), n_actions=5 + ref.num_enemies,
        obs_shape=ref.obs_size, state_shape=ref.state_size, episode_limit=100,
    )
    before = torch.get_rng_state(), np.random.get_state()
    actual = batch.reset()
    assert not np.array_equal(*actual["state"])
    states, streams = [], []
    for i in range(2):
        key, stream = world_keys(i)
        obs, state = ref.reset(key)
        view = {k: v[i] for k, v in actual.items()}
        compare_view(view, obs, ref.get_avail_actions(state), ref.agents)
        if name == "27m_vs_30m":
            # Negative control for accidental alphabetical ordering.
            with pytest.raises(AssertionError):
                compare_view(view, obs, ref.get_avail_actions(state), sorted(ref.agents))
        states.append(state)
        streams.append(stream)

    # Move toward the enemy, then shoot a legal target. Vary the movement
    # and target by agent so an incorrect agent permutation changes the result.
    active = [0, 1]
    for t in range(100):
        actions = []
        for i in active:
            choices = []
            masks = ref.get_avail_actions(states[i])
            for j, mask in enumerate(np.asarray([masks[a] for a in ref.agents])):
                shots = np.flatnonzero(mask[5:]) + 5
                move = (i + j) % 4 if t == 0 else 1
                if len(shots):
                    choices.append(shots[j % len(shots)])
                else:
                    choices.append(move if mask[move] else 4)
            actions.append(choices)

        actual, rewards, terminals, infos = batch.step(active, np.asarray(actions))
        continuing = []
        for pos, i in enumerate(active):
            streams[i], key = jax.random.split(streams[i])
            joint = dict(zip(ref.agents, np.asarray(actions[pos], dtype=np.int32)))
            obs, successor, reward, done, _ = ref.step(key, states[i], joint)
            if done["__all__"]:
                # Public step has already reset. Recover the actual last
                # observation and enemy memory from its transition subkey.
                subkey, _ = jax.random.split(key)
                obs, successor, *_ = ref.step_env(subkey, states[i], joint)
            states[i] = successor
            view = {k: v[pos] for k, v in actual.items()}
            compare_view(view, obs, ref.get_avail_actions(states[i]), ref.agents)
            for batched, single in zip(jax.tree.leaves(batch.state), jax.tree.leaves(states[i]), strict=True):
                np.testing.assert_allclose(batched[i], single, atol=2e-6, rtol=1e-6)
            np.testing.assert_allclose(rewards[pos], [reward[a] for a in ref.agents], atol=1e-7)
            assert terminals[pos] == bool(done["__all__"])
            if terminals[pos]:
                living = np.asarray(states[i].state.unit_alive)
                win = living[:ref.num_allies].any() and not living[ref.num_allies:].any()
                assert infos[pos] == {"battle_won": win}
            else:
                continuing.append(i)
        active = continuing
        if not active:
            break
    assert not active
    assert torch.equal(torch.get_rng_state(), before[0])
    np.testing.assert_equal(np.random.get_state(), before[1])


def test_wall_death_draw_deadline_and_frozen_rows():
    import jax
    import jax.numpy as jnp
    from envs.smax_wrapper import SMAXBatch

    # Stationary marines, one-shot kills. A win on the last tick earns less
    # than 1, whereas a simultaneous wipe earns exactly 1.
    batch = SMAXBatch(4, **dict(
        SETTINGS, map_name="3m", enemy_shoots=False, won_battle_bonus=0.25,
        unit_type_velocities=[0.] * 6, unit_type_health=[9.] * 6,
        unit_type_attack_ranges=[100.] * 6, world_steps_per_env_step=1,
    ))
    batch.reset()
    state = batch.state.state
    positions = state.unit_positions.at[0, 0, 0].set(0)
    positions = positions.at[1, :, 0].set(0).at[2, :3, 0].set(0)
    batch.state = batch.state.replace(state=state.replace(
        step=jnp.array([98, 0, 0, 98]), unit_positions=positions,
    ))
    # The first marine shoots before dying at the wall. Its two surviving
    # teammates still have their weapons ready on the next tick.
    data, rewards, done, infos = batch.step([0, 1, 2, 3], [[6, 4, 4]] + [[4] * 3] * 3)
    assert done == [False, True, True, False]
    assert rewards == pytest.approx([1 / 3, 1, 0, 0])
    assert infos == [{}, {"battle_won": False}, {"battle_won": False}, {}]
    assert not data["obs"][0, 0].any()
    assert data["avail_actions"][0, 0].tolist() == [0, 0, 0, 0, 1, 0, 0, 0]

    frozen = batch.state, jax.random.key_data(batch.keys)
    # Deliberately reverse the continuing rows. One times out, one wins.
    _, rewards, done, infos = batch.step([3, 0], [[4, 4, 4], [4, 5, 7]])
    assert done == [True, True] and rewards == pytest.approx([0, 2 / 3 + 0.25])
    assert infos == [{"battle_won": False}, {"battle_won": True}]
    assert batch.state.state.step.tolist() == [100, 1, 1, 100]
    after = batch.state, jax.random.key_data(batch.keys)
    for old, new in zip(jax.tree.leaves(frozen), jax.tree.leaves(after), strict=True):
        np.testing.assert_array_equal(new[1:3], old[1:3])


def test_full_deadline_fresh_random_rosters_and_reseed():
    env = REGISTRY["smax"](**dict(
        SETTINGS, map_name="smacv2_5_units", attack_mode="random",
        walls_cause_death=False, enemy_shoots=False, won_battle_bonus=0,
    ))
    first, _ = env.reset()
    first_state = env.get_state().copy()
    for step in range(1, 101):
        _, reward, terminal, truncated, info = env.step([4] * env.n_agents)
        assert reward == 0 and not truncated and terminal == (step == 100)
    assert info == {"battle_won": False}
    env.reset()
    assert not np.array_equal(first_state, env.get_state())
    assert not np.array_equal(first_state[-10:], env.get_state()[-10:])  # native unit types
    again, _ = env.reset(seed=42)
    np.testing.assert_array_equal(again, first)
    np.testing.assert_array_equal(env.get_state(), first_state)
    env.close()


@pytest.mark.parametrize("invalid", [
    {"unit_type_names": ["marine"]}, {"map_name": "missing"}, {"common_reward": False}, {"action_type": "continuous"},
    {"num_enemies": 5}, {"smacv2_position_generation": True}, {"attack_mode": "invalid"},
    {"world_steps_per_env_step": 0}, {"max_steps": 1.5}, {"unit_type_attacks": [3]},
])
def test_invalid_settings(invalid):
    with pytest.raises(ValueError):
        REGISTRY["smax"](**(SETTINGS | invalid))
