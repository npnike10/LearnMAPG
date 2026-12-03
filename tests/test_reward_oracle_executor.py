"""Independent oracle fidelity, process isolation, and cleanup checks."""
import random
import multiprocessing as mp
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch as th

from utils.reward_oracle_executor import RewardOracleExecutor
from utils.reward_oracles.stage_gate_mmdp import StageGateMMDPRewardOracle
from utils.neural_reward_oracles import ContextRewardOracle, context_spec, capture_context


class RaisingOracle:
    def evaluate(self, states, actions):
        raise ValueError('intentional oracle failure')


@pytest.mark.parametrize('kind', ['stage_gate', 'lbf', 'rware'])
@pytest.mark.parametrize('scalarisation', ['sum', 'mean'])
def test_serial_parallel_rewards_and_rng(kind, scalarisation):
    if kind == 'stage_gate':
        oracle = StageGateMMDPRewardOracle(NS(n_agents=3, n_actions=3, reward_scalarisation=scalarisation))
        states = th.nn.functional.one_hot(th.arange(24) % 4, 4).float().repeat(1, 3)
        actions = th.arange(72).reshape(24, 3) % 3
        context = None
    else:
        import gymnasium as gym
        import lbforaging, rware
        from rware.warehouse import Direction
        key = 'lbforaging:Foraging-8x8-2p-2f-v3' if kind == 'lbf' else 'rware:rware-tiny-4ag-v2'
        env = gym.make(key).unwrapped
        try:
            env.reset(seed=29)
            if kind == 'rware':
                for agent, shelf, (x, y) in zip(env.agents, env.shelfs, env.goals):
                    agent.x = shelf.x = x
                    agent.y = shelf.y = y - 1
                    agent.dir = Direction.DOWN
                    agent.carrying_shelf = shelf
                env.request_queue = [env.shelfs[0]]
                env._recalc_grid()
            else:
                env.field[:] = 0
                env.field[2, 2] = 1
                env._food_spawned = 1
                for player, pos in zip(env.players, [(2, 1), (2, 3)]):
                    player.position, player.level = pos, 1
                env._gen_valid_moves()
            spec = context_spec(env)
            oracle = ContextRewardOracle(NS(reward_oracle_spec=spec, reward_scalarisation=scalarisation))
            context = th.as_tensor(capture_context(env, spec)).expand(25, -1).clone()
            n = spec['agents']
            actions = th.arange(25 * n).reshape(25, n) % (6 if kind == 'lbf' else 5)
            actions[0] = 5 if kind == 'lbf' else 1
            states = th.zeros(25, 3)
        finally:
            env.close()
    expected = (oracle.evaluate(states, actions, context) if context is not None
                else oracle.evaluate(states, actions))
    assert expected.max() > 0
    executor = RewardOracleExecutor(oracle, 2, 7)
    torch_rng, numpy_rng, python_rng = th.get_rng_state(), np.random.get_state(), random.getstate()
    try:
        actual = executor.evaluate(states, actions, context)
        th.testing.assert_close(actual, expected, rtol=0, atol=0)
        pool = executor._pool
        pids = list(pool._processes)
        # Repeat and reorder inputs to catch result ordering and worker-state leaks.
        order = th.arange(len(states)-1, -1, -1)
        repeated = executor.evaluate(states[order], actions[order], context[order] if context is not None else None)
        th.testing.assert_close(repeated, expected[order], rtol=0, atol=0)
        assert executor._pool is pool
        assert th.equal(torch_rng, th.get_rng_state())
        assert np.array_equal(numpy_rng[1], np.random.get_state()[1])
        assert numpy_rng[2:] == np.random.get_state()[2:]
        assert python_rng == random.getstate()
    finally:
        executor.close()
    assert set(pids).isdisjoint(child.pid for child in mp.active_children())
    executor.close()  # Safe cleanup after an earlier close.
    with pytest.raises(RuntimeError, match='closed'):
        executor.evaluate(states, actions, context)


def test_worker_error_propagates_and_closes_pool():
    executor = RewardOracleExecutor(RaisingOracle(), 2, 2)
    with pytest.raises(ValueError, match='intentional oracle failure'):
        executor.evaluate(th.zeros(8, 2), th.zeros(8, 2, dtype=th.long))
    assert executor._pool is None
    assert executor._closed


@pytest.mark.parametrize('workers,chunk_size', [(-1, 1), (1.5, 1), (True, 1), (1, 0)])
def test_invalid_worker_settings(workers, chunk_size):
    with pytest.raises(ValueError):
        RewardOracleExecutor(RaisingOracle(), workers, chunk_size)


def test_serial_mode_accepts_local_oracle_and_does_not_start_pool():
    class LocalOracle:
        def evaluate(self, states, actions):
            return states[:, 0]
    executor = RewardOracleExecutor(LocalOracle())
    states = th.tensor([[2.], [3.]])
    th.testing.assert_close(executor.evaluate(states, th.zeros(2, 1)), states[:, 0])
    assert executor._pool is None
    with pytest.raises(ValueError, match='picklable'):
        RewardOracleExecutor(LocalOracle(), workers=2)
    executor.close()


@pytest.mark.parametrize('failure', [None, RuntimeError, KeyboardInterrupt])
def test_training_lifecycle_closes_learner(monkeypatch, failure):
    import run
    from test_learnmaa2c_gt import arguments, Logger
    args = arguments()
    args.runner = args.learner = 'cleanup_test'
    args.buffer_size = 2
    args.buffer_cpu_only = True
    args.checkpoint_path = ''
    args.test_interval = 100
    args.test_initial = False
    args.t_max = 0 if failure else -1
    events = []

    class Runner:
        batch_size = 2
        t_env = 0
        def __init__(self, **kwargs): pass
        def get_env_info(self):
            return dict(n_agents=3, n_actions=3, state_shape=12, obs_shape=4, episode_limit=4)
        def setup(self, **kwargs): pass
        def run(self, **kwargs): raise failure('test interruption')
        def close_env(self): events.append('env closed')

    class Learner:
        def __init__(self, *args): pass
        def close(self): events.append('learner closed')

    monkeypatch.setitem(run.r_REGISTRY, 'cleanup_test', Runner)
    monkeypatch.setitem(run.le_REGISTRY, 'cleanup_test', Learner)
    if failure:
        with pytest.raises(failure, match='test interruption'):
            run.run_sequential(args, Logger())
    else:
        run.run_sequential(args, Logger())
        assert 'env closed' in events
    assert events.count('learner closed') == 1
