"""Exact measurements of real Adam actor updates, including clipping and history."""

import numpy as np
import pytest
import torch as th

from learners.actor_critic_learner import ActorCriticLearner
from learners.drmaa2c_gt_learner import DRMAA2CGTLearner
from learners.learnmaa2c_gt_learner import LearnMAA2CGTLearner
from utils.pg_diagnostics import (
    actor_parameter_vector, copy_mac, optimizer_step_metrics, preserve_rng,
)
from utils.tabular_evaluation import exact_task_gradient
from test_pg_diagnostics import settings, setup_stagegate


def test_step_metric_definitions_and_normalization():
    g, update = np.array([2., 0.]), np.array([.5, 1.])
    metrics = optimizer_step_metrics(g, update, 2., 3.2, 1e-8)
    np.testing.assert_allclose(metrics["update_norm"], np.sqrt(1.25))
    np.testing.assert_allclose(metrics["predicted_gain"], 1.)
    np.testing.assert_allclose(metrics["actual_gain"], 1.2)
    np.testing.assert_allclose(metrics["nonlinear_residual"], .2)
    np.testing.assert_allclose(metrics["update_alignment"], 1 / np.sqrt(5))
    assert metrics["normalized_valid"] == metrics["update_alignment_valid"] == 1
    np.testing.assert_allclose(metrics["normalized_update_norm"], metrics["update_norm"] / 2)
    for key in ("predicted_gain", "actual_gain", "nonlinear_residual"):
        np.testing.assert_allclose(metrics[f"normalized_{key}"], metrics[key] / 4)


@pytest.mark.parametrize("g,update,normalized,aligned", [
    ([0., 0.], [1., 0.], False, False),
    ([1e-9, 0.], [1., 0.], False, False),
    ([1., 0.], [0., 0.], True, False),
    ([1., 0.], [1e-9, 0.], True, False),
    ([1e-8, 0.], [-1e-8, 0.], True, True),
])
def test_step_zero_norms_keep_raw_metrics_and_omit_undefined_ratios(g, update, normalized, aligned):
    metrics = optimizer_step_metrics(np.array(g), np.array(update), 1., 1., 1e-8)
    assert metrics["normalized_valid"] == int(normalized)
    assert metrics["update_alignment_valid"] == int(aligned)
    assert ("update_alignment" in metrics) == aligned
    for key in ("update_norm", "predicted_gain", "actual_gain", "nonlinear_residual"):
        assert key in metrics
        assert (f"normalized_{key}" in metrics) == normalized
    if aligned:
        np.testing.assert_allclose(metrics["update_alignment"], -1.)
    assert all(np.isfinite(value) for value in metrics.values())


@pytest.mark.parametrize("learner_type", [ActorCriticLearner, DRMAA2CGTLearner, LearnMAA2CGTLearner])
def test_checkpoint_measures_real_adam_update_after_clipping_and_with_optimizer_history(learner_type, monkeypatch):
    th.manual_seed(3)
    args = settings(pg_diagnostics_enabled=True, pg_diagnostics_initial=False, grad_norm_clip=1e-4)
    learner, batch, logger = setup_stagegate(args, learner_type)
    # Warm real Adam moments before the checkpoint. The diagnostic snapshot must
    # use the current optimizer, including its actual learning rate.
    learner.train(batch, 8, 1)
    learner.train(batch, 9, 2)
    assert not learner._pg_diagnostics.initialized
    assert all(state["step"] == 2 for state in learner.agent_optimiser.state.values())
    learner.agent_optimiser.param_groups[0]["lr"] = .003
    original_step = learner.agent_optimiser.step
    observed = []

    def record_real_step(*args, **kwargs):
        diagnostics = learner._pg_diagnostics
        with preserve_rng():
            mac = copy_mac(learner.mac)
            before = actor_parameter_vector(mac)
            reference, before_evaluation = exact_task_gradient(
                mac, diagnostics.adapter, diagnostics.transitions, diagnostics.rewards,
                learner.args.gamma, diagnostics.spec,
            )
        clipped_gradient = np.concatenate([p.grad.detach().double().cpu().numpy().ravel()
                                           for p in learner.agent_params])
        assert np.linalg.norm(clipped_gradient) <= 1.01e-4
        result = original_step(*args, **kwargs)
        with preserve_rng():
            mac = copy_mac(learner.mac)
            after = actor_parameter_vector(mac)
            _, after_evaluation = exact_task_gradient(
                mac, diagnostics.adapter, diagnostics.transitions, diagnostics.rewards,
                learner.args.gamma, diagnostics.spec,
            )
        observed.append((reference.sum(0), after - before, before_evaluation.expected_return,
                         after_evaluation.expected_return, clipped_gradient))
        return result

    monkeypatch.setattr(learner.agent_optimiser, "step", record_real_step)
    learner.train(batch, 100, 3)
    learner.train(batch, 101, 4)
    prefix = "pg_diagnostics/optimizer_step/shared/"
    events = {key.removeprefix(prefix): value for key, value, step in logger.events
              if key.startswith(prefix) and step == 100}
    assert events and {step for key, _, step in logger.events if key.startswith(prefix)} == {100}
    assert len(observed) == 2  # Exactly the two real steps, without simulated optimizer steps.
    g, update, before, after, clipped = observed[0]
    assert np.linalg.norm(update + .003 * clipped) > 1e-6  # Not a substituted SGD update.
    np.testing.assert_allclose(events["update_norm"], np.linalg.norm(update), rtol=1e-12)
    np.testing.assert_allclose(events["predicted_gain"], g @ update, rtol=1e-12)
    np.testing.assert_allclose(events["actual_gain"], after - before, atol=1e-12)
    np.testing.assert_allclose(events["nonlinear_residual"], after - before - g @ update, atol=1e-12)
    np.testing.assert_allclose(events["update_alignment"],
                               g @ update / np.linalg.norm(g) / np.linalg.norm(update), rtol=1e-12)
    assert learner._pg_diagnostics._actor_step_snapshot is None


def test_zero_learning_rate_records_zero_actual_update():
    learner, batch, logger = setup_stagegate(settings(pg_diagnostics_enabled=True))
    learner.agent_optimiser.param_groups[0]["lr"] = 0.
    learner.train(batch, 8, 1)
    prefix = "pg_diagnostics/optimizer_step/shared/"
    for key in ("update_norm", "predicted_gain", "actual_gain", "nonlinear_residual"):
        np.testing.assert_allclose(logger.stats[prefix + key], 0., atol=1e-12)
    assert logger.stats[prefix + "update_alignment_valid"] == 0
    assert prefix + "update_alignment" not in logger.stats
