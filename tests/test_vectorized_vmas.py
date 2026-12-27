"""Independent public VMAS references for the native ParallelRunner backend."""

import random
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from test_parallel_runner import config, setup_runner

vmas = pytest.importorskip("vmas")


def fixed_actions(batch, t_ep, bs, **kwargs):
    counts = batch["avail_actions"][bs, t_ep].sum(-1)
    return (torch.tensor(bs)[:, None] + torch.arange(counts.size(1)) + 1) % counts


def native_runner(args):
    args.parallel_backend = "vmas"
    mac = SimpleNamespace(init_hidden=lambda batch_size: None, select_actions=fixed_actions,
                          action_selector=None)
    return setup_runner(args, mac)


def check_rollout(env, batch, joint_actions, aggregation, logger):
    """Reconstruct the entire replay from direct calls, ignoring completed rows."""
    size, horizon = env.num_envs, batch.max_seq_length - 1
    obs, _ = env.reset(return_info=True)
    widths = [value.shape[-1] for value in obs]
    counts = torch.tensor([space.n for space in env.action_space])
    mask = torch.arange(counts.max())[None, :] < counts[:, None]
    expected = {key: torch.zeros_like(value) for key, value in batch.data.transition_data.items()}
    assert expected["obs"].shape == (size, horizon + 1, env.n_agents, max(widths))
    active = torch.ones(size, dtype=torch.bool)
    selected = active.clone()
    final_infos = []
    lengths = torch.zeros(size, dtype=torch.long)
    returns = torch.zeros(size, 1 if aggregation else env.n_agents, dtype=torch.float64)

    for t in range(horizon + 1):
        for i, value in enumerate(obs):
            expected["obs"][selected, t, i, :widths[i]] = value[selected]
        expected["state"][:, t] = expected["obs"][:, t].flatten(1)
        expected["avail_actions"][selected, t] = mask.int()
        expected["filled"][selected, t] = 1
        actions = (torch.arange(size)[:, None] + torch.arange(env.n_agents) + 1) % counts
        expected["actions"][selected, t, :, 0] = actions[selected]
        expected["actions_onehot"][selected, t] = torch.nn.functional.one_hot(
            actions[selected], int(counts.max())
        ).float()
        if not active.any():
            break

        actions[~active] = 0
        assert torch.equal(joint_actions[t], actions), "wrong full joint actions"
        obs, rewards, terminal, truncated, infos = env.step(
            [a[:, None].clone() for a in actions.T]
        )
        done = active & (terminal | truncated | (t + 1 == horizon))
        reward = torch.stack(rewards, dim=1).double()
        if aggregation == "sum":
            reward = reward.sum(1, keepdim=True)
        elif aggregation == "mean":
            reward = reward.mean(1, keepdim=True)
        # The runner accumulates returns before converting replay rewards to float32.
        returns[active] += reward[active]
        expected["reward"][active, t] = reward[active].float()
        expected["terminated"][active & terminal, t] = 1
        for i in done.nonzero().flatten():
            final_infos.append({
                f"{agent.name}/{key}": value[i].numpy()
                for agent, info in zip(env.agents, infos) for key, value in info.items()
            })
        lengths[active] += 1
        selected = active.clone()
        active &= ~done

    assert len(joint_actions) == lengths.max() and len(final_infos) == size
    for key, values in expected.items():
        torch.testing.assert_close(batch[key], values, rtol=0, atol=0, msg=key)
    steps = int(lengths.sum())
    for key in final_infos[0]:
        assert logger.stats[key + "_mean"] == [
            (steps, sum(row[key] for row in final_infos) / size)
        ]
    assert logger.stats["ep_length_mean"] == [(steps, steps / size)]
    totals = returns.numpy().sum(axis=1)
    prefix = "" if aggregation else "total_"
    assert logger.stats[prefix + "return_mean"] == [(steps, np.mean(totals))]
    assert logger.stats[prefix + "return_std"] == [(steps, np.std(totals))]
    return lengths


@pytest.mark.parametrize("scenario,size,limit,aggregation,options", [
    ("simple_spread", 1, 4, "sum", {"n_agents": 2}),
    ("simple_spread", 20, 40, "sum", {}),
    ("simple_adversary", 2, 4, None, {}),
    ("simple_speaker_listener", 10, 5, "mean", {"max_steps": 3}),
    ("navigation", 2, 5, "mean", {"shared_rew": False, "collisions": True}),
    ("sampling", 10, 100, "sum", {
        "n_agents": 4, "n_gaussians": 3, "grid_spacing": .05, "shared_rew": True,
    }),
    ("balance", 10, 30, "sum", {}),
])
def test_public_vmas(scenario, size, limit, aggregation, options):
    args = config("mappo", "vmas-" + scenario, size, limit, **options)
    args.common_reward = aggregation is not None
    args.reward_scalarisation = aggregation or "sum"
    with patch.object(vmas, "make_env", wraps=vmas.make_env) as make:
        runner = native_runner(args)
        assert not runner.ps
        assert make.call_count == 1 and make.call_args.kwargs["num_envs"] == size
    try:
        with patch.object(runner.backend.env, "step", wraps=runner.backend.env.step) as step:
            batch = runner.run()
        joint_actions = [torch.cat(call.args[0], dim=1) for call in step.call_args_list]
        reference = vmas.make_env(
            scenario, num_envs=size, seed=42, continuous_actions=False,
            dict_spaces=False, terminated_truncated=True, **options,
        )
        lengths = check_rollout(reference, batch, joint_actions, aggregation, runner.logger)
        assert runner.t_env == runner.env_steps_this_run == int(lengths.sum())
        if scenario == "balance":
            assert lengths.min() < lengths.max() == limit
        if scenario == "simple_speaker_listener":
            # VMAS draws one speaker goal for the whole batch at each full reset.
            assert lengths.tolist() == [3] * size
            assert batch["obs"][:, 0, 0].unique(dim=0).size(0) == 1
            assert batch["obs"][:, 0, 1].unique(dim=0).size(0) > 1
    finally:
        runner.close_env()


def test_interleaved_resets_and_policy_random_streams():
    args = config("maa2c", "vmas-simple_speaker_listener", size=2)
    before = (torch.get_rng_state(), np.random.get_state(), random.getstate())
    first = native_runner(args)
    other = native_runner(args)
    try:
        batches = []
        for _ in range(3):
            batch = first.run()
            twin = other.run()
            torch.testing.assert_close(batch.data.transition_data, twin.data.transition_data, rtol=0, atol=0)
            batches.append(batch["obs"][:, 0])
        assert torch.equal(torch.get_rng_state(), before[0])
        np.testing.assert_equal(np.random.get_state(), before[1])
        assert random.getstate() == before[2]
        reference = vmas.make_env(
            "simple_speaker_listener", num_envs=2, seed=42,
            continuous_actions=False, dict_spaces=False, terminated_truncated=True,
        )
        for initial in batches:
            speaker, listener = reference.reset()
            assert torch.equal(initial[:, 0, :3], speaker)
            assert torch.equal(initial[:, 1], listener)
    finally:
        first.close_env()
        other.close_env()


@pytest.mark.parametrize("change", [
    {"key": "StageGateMMDP-v0"}, {"multidiscrete_actions": True},
    {"num_envs": 99}, {"pretrained_wrapper": "unsupported"}, {"neural_reward_context": True},
])
def test_incompatible_settings_fail_explicitly(change):
    args = config("maa2c", "vmas-balance")
    args.env_args.update(change)
    with pytest.raises(ValueError):
        native_runner(args)


def test_completed_world_can_change_active_world_collision():
    # VMAS 1.5.2 checks a pair for contact if it passes a distance test in
    # ANY world. Put world 0 just beyond the line endpoint, within its margin.
    def place(env, near):
        env.scenario.line.set_pos(torch.zeros(2, 2), batch_index=None)
        env.agents[0].set_pos(
            torch.tensor([[0.433, 0.0], [0.3 if near else 0.6, 0.0]]), batch_index=None
        )

    def direct(near):
        env = vmas.make_env(
            "balance", num_envs=2, seed=42, continuous_actions=False,
            dict_spaces=False, terminated_truncated=True,
        )
        env.reset(return_info=True)
        place(env, near)
        obs, *_ = env.step([torch.zeros(2, 1, dtype=torch.long) for _ in env.agents])
        return obs[0][0]

    near, far = direct(True), direct(False)
    assert not torch.equal(near, far)
    runner = native_runner(config("maa2c", "vmas-balance"))
    try:
        runner.reset()
        place(runner.backend.env, True)
        step = runner.backend.step([0], torch.zeros(1, 3, dtype=torch.long), runner.observation_fields)
        assert torch.equal(step.observations["obs"][0, 0], near)
    finally:
        runner.close_env()


@pytest.mark.parametrize("fault", ["reward", "obs", "avail_actions", "terminated", "joint actions"])
def test_reference_detects_faults(fault):
    runner = native_runner(config("maa2c", "vmas-simple_speaker_listener"))
    try:
        with patch.object(runner.backend.env, "step", wraps=runner.backend.env.step) as step:
            batch = runner.run()
        actions = [torch.cat(call.args[0], dim=1) for call in step.call_args_list]
        if fault == "reward":
            batch["reward"].div_(2)  # mean instead of sum
        elif fault == "obs":
            batch["obs"][:] = batch["obs"].flip(0)
        elif fault == "avail_actions":
            batch["avail_actions"].fill_(1)
        elif fault == "terminated":
            batch["terminated"][:, -2] = 1  # misclassify the outer time limit
        else:
            actions[0] = actions[0].flip(0)
        env = vmas.make_env(
            "simple_speaker_listener", num_envs=2, seed=42, continuous_actions=False,
            dict_spaces=False, terminated_truncated=True,
        )
        with pytest.raises(AssertionError, match=fault):
            check_rollout(env, batch, actions, "sum", runner.logger)
    finally:
        runner.close_env()


def test_simulator_error_preserves_random_streams():
    runner = native_runner(config("maa2c", "vmas-simple_spread"))
    try:
        runner.reset()
        before = torch.get_rng_state(), np.random.get_state(), random.getstate()
        with pytest.raises(AssertionError, match="out of bounds"):
            runner.backend.step([0], torch.full((1, 3), 99), runner.observation_fields)
        assert torch.equal(torch.get_rng_state(), before[0])
        np.testing.assert_equal(np.random.get_state(), before[1])
        assert random.getstate() == before[2]
    finally:
        runner.close_env()


def test_dictionary_observations_follow_space_order():
    from gym.spaces import flatten

    runner = native_runner(config("maa2c", "vmas-football", size=2, dict_obs=True))
    try:
        batch = runner.run()
        env = vmas.make_env(
            "football", num_envs=2, seed=42, dict_obs=True, continuous_actions=False,
            dict_spaces=False, terminated_truncated=True,
        )
        observations = env.reset()
        for t in range(batch.max_seq_length):
            for i, (space, obs) in enumerate(zip(env.observation_space, observations)):
                for row in range(2):
                    expected = flatten(space, {k: v[row].numpy() for k, v in obs.items()})
                    np.testing.assert_array_equal(batch["obs"][row, t, i].numpy(), expected)
            if t < batch.max_seq_length - 1:
                observations, *_ = env.step(list(batch["actions"][:, t].unbind(1)))
    finally:
        runner.close_env()
