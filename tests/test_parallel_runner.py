"""Parallel collection, evaluation, and checkpoint contracts."""

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
import yaml

from components.action_selectors import SoftPoliciesSelector
from components.transforms import OneHot
from run import evaluate_sequential, run_sequential
from runners import REGISTRY as runner_registry
from runners.parallel_runner import ParallelRunner
from utils.logging import Logger


def config(algorithm, key, size=2, limit=3, **options):
    root = Path(__file__).parents[1] / "src/config"
    params = {}
    for path in ("default", "envs/gymma", f"algs/{algorithm}"):
        params.update(yaml.safe_load((root / f"{path}.yaml").read_text()))
    params["env_args"].update(key=key, time_limit=limit, seed=42, **options)
    params.update(
        device="cpu", use_cuda=False, seed=42, t_max=0, batch_size_run=size,
        batch_size=size, buffer_size=size, test_nepisode=2 * size, unique_token="test",
    )
    return SimpleNamespace(**params)


def setup_runner(args, mac):
    runner = ParallelRunner(args, Logger(logging.getLogger(__name__)))
    info = runner.get_env_info()
    args.n_agents = info["n_agents"]
    args.n_actions = info["n_actions"]
    scheme = {
        "state": {"vshape": info["state_shape"]},
        "obs": {"vshape": info["obs_shape"], "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": torch.long},
        "avail_actions": {"vshape": (args.n_actions,), "group": "agents", "dtype": torch.int},
        "reward": {"vshape": (1 if args.common_reward else args.n_agents,)},
        "terminated": {"vshape": (1,), "dtype": torch.uint8},
    }
    preprocess = {"actions": ("actions_onehot", [OneHot(args.n_actions)])}
    runner.setup(scheme, {"agents": args.n_agents}, preprocess, mac)
    return runner


def test_staggered_subprocess_episodes():
    args = config("maa2c", "StageGateMMDP-v0", size=3, limit=4, n_agents=2)
    calls = []

    def select(batch, t_ep, bs, **kwargs):
        calls.append(bs.copy())
        # Two successes at different times, one timeout in the middle row.
        return torch.tensor([[int(i == 2 and t_ep == 0), int(i != 1)] for i in bs])

    mac = SimpleNamespace(init_hidden=lambda batch_size: None, select_actions=select,
                          action_selector=None)
    runner = setup_runner(args, mac)
    try:
        batch = runner.run()
        # EPyMARL samples and stores one extra action on every final observation.
        assert calls == [[0, 1, 2]] * 3 + [[1, 2], [1]]
        assert runner.t_env == 9
        assert batch["filled"].squeeze(-1).tolist() == [
            [1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 1, 1, 1, 0]
        ]
        assert batch["terminated"].nonzero().tolist() == [[0, 1, 0], [2, 2, 0]]
        assert batch["reward"].sum(1).flatten().tolist() == [2, 0, 2]
        assert batch["obs"][[0, 1, 2], [2, 4, 3], 0].argmax(-1).tolist() == [2, 1, 2]
        assert torch.equal(batch["state"], batch["obs"].flatten(2))
        assert torch.equal(batch["actions_onehot"].sum(-1), batch["filled"].expand(-1, -1, 2))
        assert runner.logger.stats["episode_limit_mean"] == [(9, 1 / 3)]
        assert runner.logger.stats["ep_length_mean"] == [(9, 3)]
    finally:
        runner.close_env()
        for worker in runner.ps:
            worker.join(timeout=5)


@pytest.mark.parametrize("algorithm", ["mappo", "maa2c", "drmappo"])
@pytest.mark.parametrize("backend", ["subprocess", "vmas"])
def test_sampled_evaluation_and_checkpoint(algorithm, backend, monkeypatch, tmp_path):
    pytest.importorskip("vmas")
    pytest.importorskip("shimmy")
    preset = f"{algorithm}_vmas" if backend == "vmas" else algorithm
    args = config(preset, "vmas-simple_spread")
    assert args.runner == "parallel" and args.parallel_backend == backend
    args.local_results_path = str(tmp_path)
    assert args.test_greedy and args.action_selector == "soft_policies"
    samples, calls, policies = [], [], []
    select = SoftPoliciesSelector.select_action
    rollout = ParallelRunner.run

    def check_sample(self, agent_inputs, avail_actions, t_env, test_mode=False):
        with torch.random.fork_rng(devices=[]):
            expected = torch.distributions.Categorical(agent_inputs).sample()
        actual = select(self, agent_inputs, avail_actions, t_env, test_mode)
        assert torch.equal(actual, expected)
        if test_mode:
            samples.append((actual != agent_inputs.argmax(-1)).any().item())
        return actual

    def record(self, test_mode=False):
        policies.append([p.detach().clone() for p in self.mac.parameters()])
        batch = rollout(self, test_mode)
        calls.append((test_mode, self.t_env, batch["obs"][:, 0].clone()))
        # Gymma's outer TimeLimit does not set info["episode_limit"] for VMAS.
        assert batch["terminated"].squeeze(-1).tolist() == [[0, 0, 1, 0]] * 2
        assert batch["filled"].all()
        return batch

    monkeypatch.setattr(SoftPoliciesSelector, "select_action", check_sample)
    monkeypatch.setattr(ParallelRunner, "run", record)
    torch.manual_seed(42)
    logger = Logger(logging.getLogger(__name__))
    run_sequential(args, logger)
    assert [(test, t) for test, t, _ in calls] == [(False, 6), (True, 6), (True, 6)]
    assert len(samples) == 8 and any(samples)
    assert logger.stats["test_ep_length_mean"] == [(6, 3)]
    assert len(logger.stats["test_return_mean"]) == 1
    assert len(logger.stats["pg_loss"]) == 1
    if algorithm == "drmappo":
        assert len(logger.stats["rewards_r_loss"]) == 1
    assert not torch.equal(calls[1][2], calls[2][2])

    # Checkpoint evaluation starts a fresh environment with the same episode
    # budget as periodic evaluation. Both should produce one aggregate.
    args.checkpoint_path = str(tmp_path / "models/test")
    args.evaluate = True
    logger = Logger(logging.getLogger(__name__))
    samples.clear()
    run_sequential(args, logger)
    assert [(test, t) for test, t, _ in calls[3:]] == [(True, 6), (True, 6)]
    assert len(samples) == 8 and any(samples)
    assert torch.equal(calls[0][2], calls[3][2])
    for loaded in policies[3:]:
        torch.testing.assert_close(loaded, policies[1], rtol=0, atol=0)
    assert logger.stats["test_ep_length_mean"] == [(6, 3)]
    assert len(logger.stats["test_return_mean"]) == 1
    assert not logger.stats["pg_loss"]


@pytest.mark.parametrize("runner_name,size", [("episode", 1), ("parallel", 2)])
def test_initial_and_periodic_evaluations_log_complete_batches(runner_name, size, monkeypatch):
    args = config("maa2c", "StageGateMMDP-v0", size=size, limit=2, n_agents=2)
    args.runner = runner_name
    args.save_model = False
    args.test_initial = True
    args.test_nepisode = 4
    # Every episode lasts exactly two steps. Evaluate before and after each update.
    args.test_interval = args.t_max = 2 * size
    runner = runner_registry[runner_name]
    log = runner._log
    calls = []

    def record(self, returns, stats, prefix):
        calls.append((prefix, self.t_env, len(returns), stats["n_episodes"]))
        return log(self, returns, stats, prefix)

    monkeypatch.setattr(runner, "_log", record)
    run_sequential(args, Logger(logging.getLogger(__name__)))
    assert calls == [
        ("test_", 0, 4, 4),
        ("", 2 * size, size, size),
        ("test_", 2 * size, 4, 4),
        ("test_", 4 * size, 4, 4),
    ]


@pytest.mark.parametrize("batch_size", [1, 10, 20])
@pytest.mark.parametrize("save_replay", [False, True])
def test_checkpoint_budget_counts_episodes(batch_size, save_replay):
    args = SimpleNamespace(test_nepisode=100, save_replay=save_replay)
    runner = Mock(batch_size=batch_size)
    evaluate_sequential(args, runner)
    expected = [call.run(test_mode=True)] * (100 // batch_size)
    if save_replay:
        expected.append(call.save_replay())
    assert runner.mock_calls == expected + [call.close_env()]


def test_explicit_backend_requires_parallel_runner():
    args = config("maa2c", "vmas-simple_spread", size=1)
    args.runner = "episode"
    args.parallel_backend = "vmas"
    with pytest.raises(ValueError, match="runner=parallel"):
        run_sequential(args, Logger(logging.getLogger(__name__)))
