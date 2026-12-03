"""Rolling statistics of the gradients from real training actor updates."""

import numpy as np
import pytest
import torch as th

from learners.actor_critic_learner import ActorCriticLearner
from learners.drmaa2c_gt_learner import DRMAA2CGTLearner
from learners.learnmaa2c_gt_learner import LearnMAA2CGTLearner
from test_pg_diagnostics import settings, setup_stagegate


@pytest.mark.parametrize("learner_type", [ActorCriticLearner, DRMAA2CGTLearner, LearnMAA2CGTLearner])
def test_std_uses_every_actual_unclipped_actor_gradient_without_diagnostics(learner_type, monkeypatch):
    th.manual_seed(5)
    args = settings(pg_diagnostics_enabled=False, agent_grad_norm_std_window=3,
                    learner_log_interval=3, grad_norm_clip=1e-10)
    learner, batch, logger = setup_stagegate(args, learner_type)
    actor_ids = [id(p) for p in learner.agent_params]
    original_clip = th.nn.utils.clip_grad_norm_
    norms = []

    def record_clip(parameters, *args, **kwargs):
        parameters = list(parameters)
        is_actor = [id(p) for p in parameters] == actor_ids
        if is_actor:
            expected = th.linalg.vector_norm(th.cat([p.grad.flatten() for p in parameters]))
        norm = original_clip(parameters, *args, **kwargs)
        if is_actor:
            th.testing.assert_close(norm, expected)
            norms.append(norm.item())
            clipped = th.linalg.vector_norm(th.cat([p.grad.flatten() for p in parameters]))
            assert clipped <= 1.01e-10
        return norm

    monkeypatch.setattr(th.nn.utils, "clip_grad_norm_", record_clip)
    for step in range(1, 8):
        learner.train(batch, step, step)
        assert list(learner._actor_grad_norms) == norms[-3:]

    events = [(step, value) for key, value, step in logger.events if key == "agent_grad_norm_std"]
    assert [step for step, _ in events] == [4, 7]
    for step, value in events:
        np.testing.assert_allclose(value, np.std(norms[step - 3:step], ddof=1), rtol=1e-12)
    assert any(value > 1e-10 for _, value in events)
    assert len(norms) == 7
    assert not any(key.startswith("pg_diagnostics/") for key, _, _ in logger.events)


def test_std_warmup_and_window_eviction():
    learner, _, logger = setup_stagegate(settings(agent_grad_norm_std_window=3))
    for step, norm in enumerate([1., 4., 8., 2.], 1):
        learner._record_actor_grad_norm(th.tensor(norm), step)
        if step == 1:
            assert "agent_grad_norm_std" not in logger.stats
        else:
            values = [1., 4., 8., 2.][:step][-3:]
            np.testing.assert_allclose(logger.stats["agent_grad_norm_std"], np.std(values, ddof=1))


@pytest.mark.parametrize("window", [0, 1, -1, 2.5, True])
def test_invalid_window_rejected(window):
    with pytest.raises(ValueError, match="agent_grad_norm_std_window"):
        setup_stagegate(settings(agent_grad_norm_std_window=window))
