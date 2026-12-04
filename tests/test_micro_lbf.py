from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("lbforaging")

from envs.micro_lbf import MicroLBF
from utils.dynamics_adapters.micro_lbf import MicroLBFAdapter
from utils.neural_reward_oracles import ContextRewardOracle, capture_context, context_spec
from utils.reward_oracles.micro_lbf import MicroLBFRewardOracle


def test_all_rows_match_simulator_and_context_oracle():
    env = MicroLBF()
    initial, _ = env.reset(seed=71)
    field = env.field.copy()
    args = SimpleNamespace(n_agents=2, n_actions=6, reward_scalarisation="sum", tabular_max_rows=8192,
                           env_args=dict(key="Foraging-micro-4x4-2p-1f-coop-v3", time_limit=50),
                           reward_oracle_spec=context_spec(env))
    adapter = MicroLBFAdapter(args)
    inputs = adapter.get_policy_inputs()
    assert inputs["obs"].shape == (211, 2, 9)
    assert inputs["avail_actions"].all()
    np.testing.assert_array_equal(initial, inputs["obs"][0])
    states = torch.tensor(inputs["state"])
    torch.testing.assert_close(adapter.states_to_indices(states), torch.arange(211))
    actions = torch.tensor(list(product(range(6), repeat=2)))
    oracle = MicroLBFRewardOracle(args)
    context_oracle = ContextRewardOracle(args)
    for state in adapter.get_non_terminal_states():
        obs = inputs["obs"][state]
        transitions = adapter.get_transition_probabilities(np.full(36, state), actions.numpy())
        observed, rewards = [], []
        for joint in actions.tolist():
            env.field[:] = field
            for agent, o in zip(env.players, obs):
                agent.position = tuple(map(int, o[3:5]))
            env.current_step = 49
            env._game_over = False
            env._gen_valid_moves()
            context = capture_context(env, args.reward_oracle_spec)
            following, reward, terminated, truncated, info = env.step(joint)
            assert terminated != truncated and info["episode_limit"] == truncated
            observed.append(np.concatenate(following))
            rewards.append(sum(reward))
        ids = adapter.states_to_indices(torch.tensor(np.array(observed)))
        np.testing.assert_array_equal(transitions.argmax(1), ids)
        batch = states[state].expand(36, -1)
        expected = torch.tensor(rewards, dtype=batch.dtype)
        torch.testing.assert_close(oracle.evaluate(batch, actions), expected)
        torch.testing.assert_close(context_oracle.evaluate(batch, actions, torch.tensor(context).expand(36, -1)), expected)
    env.close()


def test_parallel_replay_bootstraps_timeout():
    from test_learnmaa2c_gt import arguments, Logger, FixedMAC, replay_scheme
    from runners.parallel_runner import ParallelRunner

    args = arguments(n=2, n_actions=6)
    args.env_args = dict(key="lbforaging:Foraging-micro-4x4-2p-1f-coop-v3",
                         seed=1, pretrained_wrapper=None, time_limit=2)
    runner = ParallelRunner(args, Logger())
    scheme = replay_scheme(2)
    scheme["state"]["vshape"] = 18
    scheme["obs"]["vshape"] = 9
    scheme["avail_actions"]["vshape"] = (6,)
    try:
        runner.setup(scheme, {"agents": 2}, {}, FixedMAC(2))
        batch = runner.run()
        assert not batch["terminated"].any()
        assert batch["filled"][:, 2].all()
        assert (batch["state"][:, 2, 2] == 2).all()
    finally:
        runner.close_env()
        for worker in runner.ps:
            worker.join(timeout=5)


def test_reset_restores_fixed_layout_after_previous_episode():
    env = MicroLBF()
    try:
        initial, _ = env.reset(seed=1)
        for seed in (2, 3, 4):
            for _ in range(50):
                env.step((0, 0))
            reset, _ = env.reset(seed=seed)
            np.testing.assert_array_equal(reset, initial)
    finally:
        env.close()


def test_navigation_start_model_and_collection_measurements():
    args = SimpleNamespace(n_agents=2, n_actions=6, tabular_max_rows=8192,
                           env_args=dict(key="Foraging-micro-4x4-2p-1f-coop-v3",
                                         time_limit=50, navigation_start=True))
    adapter = MicroLBFAdapter(args)
    env = MicroLBF(navigation_start=True)
    try:
        for seed in (1, 2, 3):
            obs, _ = env.reset(seed=seed)
            np.testing.assert_array_equal(obs, adapter.obs[adapter.get_initial_state_distribution().argmax()])
            assert list(obs[0]) == [2,1,2,0,0,1,0,3,1]
            assert sum(env.step((5,5))[1]) == 0
        env.reset()
        for joint in ((2,2),(2,2),(0,3),(5,5)):
            _, reward, done, cutoff, info = env.step(joint)
        assert done and not cutoff and sum(reward) == 1
        assert info["reached_ready"] == 1 and info["first_ready_steps"] == 3
        env.reset()
        for _ in range(50):
            _, reward, done, cutoff, info = env.step((0,0))
        assert cutoff and not done and info["first_ready_steps"] == 50 and info["reached_ready"] == 0
    finally:
        env.close()
