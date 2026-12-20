"""Trace real EPyMARL collection and updates on matching VMAS experience."""

from copy import deepcopy
import logging

import numpy as np
import pytest
import torch

import run
from test_parallel_runner import config
from utils.logging import Logger


def capture_update(args, monkeypatch):
    """Capture the normal replay, optimizer and evaluation path without changing its RNG."""
    args.save_model = False
    logger = Logger(logging.getLogger(__name__))
    trace = {key: [] for key in (
        "rollouts", "decisions", "targets", "advantages", "losses", "gradients",
    )}
    build_runner = run.r_REGISTRY[args.runner]
    build_learner = run.le_REGISTRY[args.learner]
    backward = torch.Tensor.backward

    def runner_factory(**kwargs):
        runner = build_runner(**kwargs)
        rollout = runner.run

        def record_rollout(test_mode=False):
            batch = rollout(test_mode)
            trace["rollouts"].append((test_mode, runner.t_env, deepcopy(vars(batch.data))))
            return batch

        runner.run = record_rollout
        return runner

    def learner_factory(mac, *params):
        learner = build_learner(mac, *params)
        select = mac.action_selector.select_action
        targets = learner.nstep_returns
        critic_update = learner.train_critic_sequential

        def record_selection(probs, mask, t_env, test_mode):
            actions = select(probs, mask, t_env, test_mode)
            trace["decisions"].append((
                test_mode, t_env, probs.detach().clone(), mask.clone(),
                actions.clone(), mac.hidden_states.detach().clone(),
            ))
            return actions

        def record_targets(*inputs):
            result = targets(*inputs)
            trace["targets"].append(result.detach().clone())
            return result

        def record_advantages(*inputs):
            result = critic_update(*inputs)
            trace["advantages"].append(result[0].detach().clone())
            return result

        mac.action_selector.select_action = record_selection
        learner.nstep_returns = record_targets
        learner.train_critic_sequential = record_advantages
        trace["learner"] = learner
        return learner

    def record_backward(loss, *params, **kwargs):
        result = backward(loss, *params, **kwargs)
        trace["losses"].append(loss.item())
        learner = trace["learner"]
        # Both learners alternate critic then actor, with clipping after backward.
        params = learner.critic_params if len(trace["losses"]) % 2 else learner.agent_params
        trace["gradients"].append([p.grad.clone() for p in params])
        return result

    with monkeypatch.context() as patch, torch.random.fork_rng(devices=[]):
        patch.setitem(run.r_REGISTRY, args.runner, runner_factory)
        patch.setitem(run.le_REGISTRY, args.learner, learner_factory)
        patch.setattr(torch.Tensor, "backward", record_backward)
        torch.manual_seed(args.seed)
        state = np.random.get_state()
        try:
            np.random.seed(args.seed)
            run.run_sequential(args, logger)
        finally:
            np.random.set_state(state)

    learner = trace.pop("learner")
    trace.update(
        actor=learner.mac.agent.state_dict(),
        critic=learner.critic.state_dict(),
        target_critic=learner.target_critic.state_dict(),
        actor_optimizer=learner.agent_optimiser.state_dict(),
        critic_optimizer=learner.critic_optimiser.state_dict(),
        reward_stats=vars(learner.rew_ms),
        logs=dict(logger.stats),
    )
    if hasattr(learner, "old_mac"):
        trace["old_actor"] = learner.old_mac.agent.state_dict()
    return trace


@pytest.mark.parametrize("algorithm", ["mappo", "maa2c"])
def test_singleton_matches_subprocess_through_update(algorithm, monkeypatch):
    pytest.importorskip("vmas")
    pytest.importorskip("shimmy")
    # simple_spread has identical full and indexed reset draws for a single world.
    args = config(algorithm, "vmas-simple_spread", size=1, limit=12)
    reference = capture_update(args, monkeypatch)
    args.parallel_backend = "vmas"
    native = capture_update(args, monkeypatch)
    epochs = getattr(args, "epochs", 1)
    assert len(native["targets"]) == len(native["advantages"]) == epochs
    assert len(native["losses"]) == len(native["gradients"]) == 2 * epochs
    assert len(native["decisions"]) == 3 * 13
    assert native["actor_optimizer"]["state"] and native["critic_optimizer"]["state"]
    torch.testing.assert_close(native, reference, rtol=0, atol=0)
