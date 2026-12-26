"""Compare registry rollouts against independent calls to public POGEMA."""

from contextlib import closing

import numpy as np
import pytest

from envs import REGISTRY

pogema = pytest.importorskip("pogema", minversion="2.0.0a0")


def check_observation(env, reference, obs, native, infos):
    # The public dicts use insertion order for local fields, then global fields.
    expected = np.stack([
        np.concatenate([np.ravel(v) for v in row.values()]) if isinstance(row, dict)
        else np.ravel(row)
        for row in native
    ]).astype(np.float32)
    state = reference.get_state().astype(np.float32)
    assert expected.shape == (env.n_agents, env.get_obs_size())
    assert state.shape == (env.get_state_size(),)
    np.testing.assert_array_equal(np.asarray(obs), expected, strict=True)
    np.testing.assert_array_equal(np.asarray(env.get_obs()), expected, strict=True)
    np.testing.assert_array_equal(env.get_state(), state, strict=True)
    for i, info in enumerate(infos):
        mask = [1] * 5 if info["is_active"] else [1, 0, 0, 0, 0]
        np.testing.assert_array_equal(env.get_obs_agent(i), expected[i])
        np.testing.assert_array_equal(env.get_avail_agent_actions(i), mask)
        np.testing.assert_array_equal(env.get_avail_actions()[i], mask)


def compare_rollout(actions, aggregation="sum", **settings):
    limit = len(actions)
    config = pogema.GridConfig(**settings, integration=None, max_episode_steps=limit)
    adapter = REGISTRY["pogema"](
        **settings, key="random", time_limit=limit, seed=7,
        common_reward=aggregation is not None, reward_scalarisation=aggregation or "sum",
    )
    rewards = []
    collision_changed_action = False
    with closing(adapter) as env, closing(pogema.pogema_v0(config)) as reference:
        assert env.get_total_actions() == 5 and env.episode_limit == limit
        native, infos = reference.reset(seed=43)
        obs, _ = env.reset(seed=43)
        check_observation(env, reference, obs, native, infos)
        for joint in actions:
            proposed = np.where([info["is_active"] for info in infos], joint, 0)
            # Soft collisions rewrite the public simulator's input in place.
            submitted = proposed.tolist()
            native, reward, term, trunc, infos = reference.step(submitted)
            collision_changed_action |= submitted != proposed.tolist()
            rollout_action = proposed.copy()
            obs, actual, terminal, cutoff, metrics = env.step(rollout_action)
            np.testing.assert_array_equal(rollout_action, proposed)
            check_observation(env, reference, obs, native, infos)
            assert (terminal, cutoff) == (all(term), all(trunc))
            expected = {"sum": sum(reward), "mean": np.mean(reward), None: reward}
            np.testing.assert_allclose(actual, expected[aggregation], atol=0, rtol=1e-7)
            rewards.append(reward)
            assert metrics == {
                f"pogema_{k.lower()}": v for k, v in infos[0].get("metrics", {}).items()
            }
            if terminal or cutoff:
                break
        assert terminal or cutoff
    return rewards, collision_changed_action


@pytest.mark.parametrize("mode", ["finish", "nothing", "restart"])
@pytest.mark.parametrize("collision", ["priority", "block_both", "soft"])
@pytest.mark.parametrize("observation", ["default", "POMAPF", "MAPF"])
def test_random_map(mode, collision, observation):
    compare_rollout(
        np.random.default_rng(21).integers(0, 5, (12, 4)),
        size=8, density=0.3, num_agents=4, obs_radius=2, on_target=mode,
        collision_system=collision, observation_type=observation,
    )


@pytest.mark.parametrize("collision", ["priority", "block_both", "soft"])
def test_contested_cell_swap_wall_and_following_agent(collision):
    # In row one, contest a free cell and then hit the wall. In row two,
    # attempt to swap and then to follow the agent moving out of the way.
    _, changed = compare_rollout(
        [[4, 3, 4, 3], [1, 1, 4, 4]], map=[[1] * 6] + [[0] * 6 for _ in range(3)],
        agents_xy=[[1, 0], [1, 2], [2, 0], [2, 1]], targets_xy=[[3, i] for i in range(4)],
        num_agents=4, obs_radius=1, collision_system=collision, observation_type="MAPF",
    )
    assert changed == (collision == "soft")


@pytest.mark.parametrize("aggregation", ["sum", "mean", None])
@pytest.mark.parametrize("mode,expected", [
    ("finish", [[1, 0], [0, 1]]),
    ("nothing", [[0, 0], [1, 1]]),
    ("restart", [[1, 0], [1, 1]]),
])
def test_staggered_goals_and_success_at_time_limit(aggregation, mode, expected):
    targets = [[[0, 1], [0, 2], [0, 3]], [[2, 2], [2, 3]]] if mode == "restart" else [[0, 1], [2, 2]]
    rewards, _ = compare_rollout(
        [[4, 4], [4 if mode == "restart" else 0, 4]], aggregation,
        size=4, density=0, num_agents=2, obs_radius=1, on_target=mode,
        agents_xy=[[0, 0], [2, 0]], targets_xy=targets,
    )
    assert rewards == expected


def test_ascii_map_early_success():
    rewards, _ = compare_rollout(
        [[4, 4], [0, 0]], map="aA#.\nbB..", num_agents=2, obs_radius=1, on_target="finish",
    )
    assert rewards == [[1, 1]]


@pytest.mark.parametrize("pools", [
    {},
    dict(possible_agents_xy=[[0, j] for j in range(5)],
         possible_targets_xy=[[4, j] for j in range(5)], density=0),
])
def test_new_scenarios_and_explicit_reseed(pools):
    settings = dict(width=7, height=5, num_agents=2, obs_radius=2, **pools)
    wrapper = REGISTRY["pogema"](key="random", time_limit=4, seed=42, common_reward=True,
                                 reward_scalarisation="sum", **settings)
    with closing(wrapper) as env:
        sequence = []
        for _ in range(4):
            env.reset()
            sequence.append(env.get_state())
        assert len({state.tobytes() for state in sequence}) == len(sequence)
        for i, expected in enumerate(sequence):
            env.reset(seed=42 if i == 0 else None)
            np.testing.assert_array_equal(env.get_state(), expected)

        with closing(pogema.pogema_v0(pogema.GridConfig(**settings))) as ref:
            ref.reset(seed=91)
            env.reset(seed=91)
            np.testing.assert_array_equal(env.get_state(), ref.get_state().astype(np.float32))


@pytest.mark.parametrize("invalid", [
    {"time_limit": 0}, {"max_episode_steps": 42}, {"num_agnts": 4}, {"auto_reset": True},
    {"width": 1, "height": 4}, {"agents_xy": [[0, 1]]},
])
def test_invalid_task_rejected(invalid):
    args = dict(key="random", time_limit=4, seed=1, common_reward=True, reward_scalarisation="sum")
    with pytest.raises(ValueError):
        REGISTRY["pogema"](**{**args, **invalid})
