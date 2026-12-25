"""Test paper and tuning schedules without training or external services."""

from contextlib import ExitStack
import json
import socket
from types import SimpleNamespace

import pytest

from utils.run_control import RunControl


@pytest.fixture
def args(monkeypatch):
    monkeypatch.setenv("EPYMARL_EVAL_INTERVALS", "40")
    monkeypatch.delenv("EPYMARL_CONTROL_FD", raising=False)
    return SimpleNamespace(
        t_max=4000, test_interval=100, test_initial=True, test_final=True,
        test_nepisode=100, batch_size_run=10, common_reward=True,
    )


def evaluation(step, score=1.0):
    return SimpleNamespace(stats={"test_return_mean": [(step, score)]})


def test_ordinary_training_is_opted_out(monkeypatch):
    monkeypatch.delenv("EPYMARL_EVAL_INTERVALS", raising=False)
    monkeypatch.delenv("EPYMARL_CONTROL_FD", raising=False)
    with ExitStack() as resources:
        assert RunControl.from_env(SimpleNamespace(), resources) is None
        monkeypatch.setenv("EPYMARL_CONTROL_FD", "5")
        with pytest.raises(ValueError, match="EPYMARL_EVAL_INTERVALS"):
            RunControl.from_env(SimpleNamespace(), resources)


@pytest.mark.parametrize("key,value", [
    ("t_max", 0), ("t_max", 4001), ("test_interval", 101),
    ("test_initial", False), ("test_final", False), ("test_nepisode", 90),
    ("batch_size_run", 5), ("common_reward", False), ("checkpoint_path", "saved"),
    ("evaluate", True),
])
def test_reject_incompatible_protocol(args, key, value):
    setattr(args, key, value)
    with ExitStack() as resources, pytest.raises(ValueError):
        RunControl.from_env(args, resources)


def test_paper_grid_does_not_drift_after_late_rollouts(args):
    with ExitStack() as resources:
        control = RunControl.from_env(args, resources)
        assert control.limit == args.t_max
        for i in range(41):
            target = 100 * i
            actual = target + (17 if i % 2 else 0)
            assert not control.due(target - 1)
            assert control.due(target)
            assert control.evaluated(actual, evaluation(actual))
            assert not control.due(actual)
        assert not control.due(4100)


def test_reject_skipped_or_repeated_evaluation(args):
    with ExitStack() as resources:
        control = RunControl.from_env(args, resources)
        with pytest.raises(RuntimeError, match="Skipped evaluation at step 0"):
            control.due(1)
        control.evaluated(0, evaluation(0))
        with pytest.raises(RuntimeError, match="Unexpected"):
            control.evaluated(0, evaluation(0))
        with pytest.raises(RuntimeError, match="Skipped evaluation at step 100"):
            control.due(200)


@pytest.mark.parametrize("history,error", [
    ([], RuntimeError), ([(0, 1)], RuntimeError), ([(100, 1), (100, 2)], RuntimeError),
    ([(100, float("nan"))], ValueError), ([(100, float("inf"))], ValueError),
])
def test_only_current_finite_team_scores(args, history, error):
    with ExitStack() as resources:
        control = RunControl.from_env(args, resources)
        control.evaluated(0, evaluation(0))
        logger = SimpleNamespace(stats={"test_return_mean": history, "return_mean": [(100, 7)]})
        with pytest.raises(error, match="test_return_mean"):
            control.evaluated(100, logger)


@pytest.mark.parametrize("decisions,last", [
    (b"prune\n", 5), (b"continue\nprune\n", 10), (b"continue\ncontinue\n", 20),
    (b"", None), (b"invalid\n", None),
])
def test_tuning_protocol(args, monkeypatch, decisions, last):
    parent, child = socket.socketpair()
    parent.settimeout(2)
    with parent, child, parent.makefile("rb") as events:
        monkeypatch.setenv("EPYMARL_CONTROL_FD", str(child.detach()))
        with ExitStack() as resources:
            control = RunControl.from_env(args, resources)
            assert control.limit == 2000 and args.t_max == 4000
            # EOF after the last decision catches extra reads without hanging.
            parent.sendall(decisions)
            parent.shutdown(socket.SHUT_WR)
            for i in range((last or 5) + 1):
                step = 100 * i + (2 if i else 0)
                if last is None and i == 5:
                    with pytest.raises(RuntimeError, match="decision"):
                        control.evaluated(step, evaluation(step))
                    break
                keep = control.evaluated(step, evaluation(step, -i / 2))
                assert json.loads(events.readline()) == {"index": i, "step": step, "value": -i / 2}
                assert keep == (last is None or i < last or i == 20)
            if last is not None:
                assert not control.due(100 * (last + 1))
        # A malformed reply also closes the inherited socket on exit.
        assert len(events.readlines()) == int(last is None)
