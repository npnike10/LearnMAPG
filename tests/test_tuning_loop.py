"""Exercise the EPyMARL control flow without a simulator, policy or optimizer."""

import json
import logging
import socket
from types import SimpleNamespace

import pytest
import torch

import run
from components.episode_buffer import EpisodeBatch
from utils.logging import Logger


def simulate(monkeypatch, *, paper=True, decisions=None, rollout=100):
    args = SimpleNamespace(
        runner="stub", learner="stub", mac="stub", common_reward=True,
        t_max=4000, test_initial=True, test_final=True, test_interval=100,
        test_nepisode=100, batch_size_run=10, batch_size=10, buffer_size=10,
        device="cpu", buffer_cpu_only=True, use_cuda=False, checkpoint_path="",
        log_interval=10000, save_model=False,
    )
    trace = SimpleNamespace(updates=[], evaluations=[], messages=[], closed=[])
    logger = Logger(logging.getLogger(__name__))

    class Runner:
        t_env = 0
        batch_size = 10

        def get_env_info(self):
            return dict(n_agents=2, n_actions=2, obs_shape=1, state_shape=1, episode_limit=10)

        def setup(self, scheme, groups, **kwargs):
            self.batch = EpisodeBatch(scheme, groups, self.batch_size, 11)
            self.batch["filled"].fill_(1)

        def run(self, test_mode=False):
            # Both collection and evaluation consume the same RNG, as for MAPPO.
            sample = torch.rand(()).item()
            if test_mode:
                trace.evaluations.append((self.t_env, sample))
                if len(trace.evaluations) % 10 == 0:
                    score = sum(v for _, v in trace.evaluations[-10:]) / 10
                    logger.log_stat("test_return_mean", score, self.t_env)
                return
            self.t_env += rollout
            self.batch["reward"].fill_(sample)
            return self.batch

        def close_env(self):
            trace.closed.append(self.t_env)

    def update(batch, step, episode):
        trace.updates.append((step, episode, batch["reward"][0, 0, 0].item(), args.t_max))

    monkeypatch.setitem(run.r_REGISTRY, "stub", lambda **kw: Runner())
    monkeypatch.setitem(run.mac_REGISTRY, "stub", lambda *a: object())
    monkeypatch.setitem(run.le_REGISTRY, "stub", lambda *a: SimpleNamespace(train=update))
    monkeypatch.delenv("EPYMARL_CONTROL_FD", raising=False)
    monkeypatch.delenv("EPYMARL_EVAL_INTERVALS", raising=False)
    if paper:
        monkeypatch.setenv("EPYMARL_EVAL_INTERVALS", "40")

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(527)
        if decisions is None:
            run.run_sequential(args, logger)
        else:
            parent, child = socket.socketpair()
            parent.settimeout(2)
            with parent, child, parent.makefile("rb") as events:
                monkeypatch.setenv("EPYMARL_CONTROL_FD", str(child.detach()))
                parent.sendall(decisions)
                parent.shutdown(socket.SHUT_WR)
                run.run_sequential(args, logger)
                trace.messages = [json.loads(line) for line in events]
    return trace


def test_controller_preserves_update_and_evaluation_prefix(monkeypatch):
    ordinary = simulate(monkeypatch, paper=False)
    paper = simulate(monkeypatch)
    tuned = simulate(monkeypatch, decisions=b"continue\ncontinue\n")
    # The legacy loop intentionally takes one more rollout on exact equality.
    assert ordinary.closed == [4100]
    assert paper.closed == [4000]
    assert tuned.closed == [2000]
    assert paper.updates == ordinary.updates[:40]
    assert tuned.updates == paper.updates[:20]
    assert paper.evaluations == ordinary.evaluations[:410]
    assert tuned.evaluations == paper.evaluations[:210]
    assert all(u[-1] == 4000 for u in tuned.updates)


@pytest.mark.parametrize("decisions,index", [
    (b"prune\n", 5), (b"continue\nprune\n", 10), (b"continue\ncontinue\n", 20),
])
def test_crossing_rollouts_use_absolute_targets_and_close_once(monkeypatch, decisions, index):
    trace = simulate(monkeypatch, decisions=decisions, rollout=70)
    actual = [((100 * i + 69) // 70) * 70 for i in range(index + 1)]
    assert trace.closed == [actual[-1]]
    assert [u[0] for u in trace.updates] == list(range(70, actual[-1] + 1, 70))
    assert [s for s, _ in trace.evaluations] == [s for s in actual for _ in range(10)]
    assert trace.messages == [
        {"index": i, "step": step, "value": sum(v for _, v in trace.evaluations[10*i:10*i+10]) / 10}
        for i, step in enumerate(actual)
    ]
