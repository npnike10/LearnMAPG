"""Independent exact-gradient checks and diagnostic/training isolation tests."""

import copy
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch as th

from controllers.basic_controller import BasicMAC
from envs.gymma import GymmaWrapper
from learners.actor_critic_learner import ActorCriticLearner
from learners.drmaa2c_gt_learner import DRMAA2CGTLearner
from learners.learnmaa2c_gt_learner import LearnMAA2CGTLearner
from utils.dynamics_adapters.stage_gate_mmdp import StageGateMMDPDynamicsAdapter
from utils.dynamics_adapters import FullEnumerationDynamicsAdapter, TabularDynamicsAdapter
from utils.pg_diagnostics import (
    GradientMoments, PolicyGradientDiagnostics, copy_mac, frozen_estimator_gradients,
    model_batch, preserve_rng,
)
from utils.reward_oracles.stage_gate_mmdp import StageGateMMDPRewardOracle
from utils.rl_utils import build_masks
from utils.tabular_evaluation import exact_task_gradient, tabular_policy
from test_learnmaa2c_gt import arguments, replay_scheme, TinyModel, TinyOracle, Logger


class RecordingLogger(Logger):
    def __init__(self):
        super().__init__()
        self.events, self.messages = [], []
        self.console_logger = SimpleNamespace(info=self.messages.append, error=self.messages.append)

    def log_stat(self, name, value, step):
        super().log_stat(name, value, step)
        self.events.append((name, value, step))


def settings(**overrides):
    values = dict(batch_size=2, seed=7, episode_limit=4, pg_diagnostics_batches=2,
                  pg_diagnostics_interval=100)
    values.update(overrides)
    return arguments(**values)


def setup_stagegate(args, learner_type=ActorCriticLearner):
    adapter = StageGateMMDPDynamicsAdapter(args)
    oracle = StageGateMMDPRewardOracle(args)
    scheme = replay_scheme(args.n_agents)
    logger = RecordingLogger()
    mac = BasicMAC(scheme, {"agents": args.n_agents}, args)
    learner = learner_type(mac, scheme, logger, args)
    with th.no_grad():
        policy = tabular_policy(mac, adapter).double().numpy()
    batch = model_batch(adapter, oracle, adapter.get_diagnostic_spec(), policy, args.batch_size,
                        scheme, "cpu", np.random.default_rng(19))
    return learner, batch, logger


@pytest.mark.parametrize("gamma", [.9, 0.])
def test_exact_score_gradient_matches_autodiff_expected_original_return(gamma):
    args = settings(n_actions=2, gamma=gamma)
    model, oracle = TinyModel(args, mask_action=False), TinyOracle()
    scheme = replay_scheme(3)
    scheme["obs"]["vshape"] = scheme["state"]["vshape"] = 3
    scheme["avail_actions"]["vshape"] = (2,)
    mac = BasicMAC(scheme, {"agents": 3}, args)
    mac.agent.double()
    p, _, r = model.get_effective_transitions_and_rewards(oracle)
    spec = {"objective": "discounted"}
    actual, evaluation = exact_task_gradient(mac, model, p, r, args.gamma, spec)
    # Independent differentiable Bellman evaluation, including derivatives of
    # occupancy implicitly through the Bellman inverse.
    policy = tabular_policy(mac, model)
    rows = model.get_effective_action_rows()
    blocks = []
    for position, state in enumerate(model.get_non_terminal_states()):
        joint = th.ones(rows.slices[state].stop - rows.slices[state].start, dtype=th.float64)
        for column, agent in enumerate(rows.active_agents[state]):
            joint = joint * policy[position, agent, rows.actions[state][:, column]]
        blocks.append(joint)
    probs = th.cat(blocks)
    p_pi = th.stack([probs[rows.slices[s]] @ th.tensor(p[rows.slices[s]])
                     for s in model.get_non_terminal_states()])
    r_pi = th.stack([probs[rows.slices[s]] @ th.tensor(r[rows.slices[s], 0])
                     for s in model.get_non_terminal_states()])
    value = th.linalg.solve(th.eye(2, dtype=th.float64) - args.gamma * p_pi, r_pi)
    task_return = th.tensor(model.get_initial_state_distribution().ravel()) @ value
    expected = th.cat([g.reshape(-1) for g in th.autograd.grad(task_return, list(mac.parameters()))]).detach().numpy()
    np.testing.assert_allclose(actual.sum(0), expected, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(evaluation.expected_return, task_return.item(), rtol=1e-12)
    assert not actual[1].any()  # Agent 1 is inactive in every model state.


def test_exact_reference_reduced_and_full_action_models_agree():
    args = settings(n_actions=2)
    model = TinyModel(args, mask_action=True)
    full = FullEnumerationDynamicsAdapter(args, model)
    scheme = replay_scheme(3)
    scheme["obs"]["vshape"] = scheme["state"]["vshape"] = 3
    mac = BasicMAC(scheme, {"agents": 3}, args)
    mac.agent.double()
    results = []
    for adapter in (model, full):
        p, _, r = adapter.get_effective_transitions_and_rewards(TinyOracle())
        results.append(exact_task_gradient(mac, adapter, p, r, args.gamma, {"objective": "discounted"})[0])
    np.testing.assert_allclose(*results, atol=1e-11, rtol=1e-10)


@pytest.mark.parametrize("horizon", [2, 3, 5])
@pytest.mark.parametrize("as_terminal", [False, True])
def test_stagegate_model_batches_match_real_wrapper(horizon, as_terminal):
    args = settings()
    args.env_args["time_limit"] = horizon
    adapter = StageGateMMDPDynamicsAdapter(args)
    oracle = StageGateMMDPRewardOracle(args)
    # Each agent selects its own index, deterministically advancing every stage.
    policy = np.broadcast_to(np.eye(3), (3, 3, 3))
    batch = model_batch(adapter, oracle, adapter.get_diagnostic_spec(), policy, 2,
                        replay_scheme(3), "cpu", np.random.default_rng(3),
                        truncation_as_termination=as_terminal)
    env = GymmaWrapper(key="StageGateMMDP-v0", time_limit=horizon, pretrained_wrapper=None,
                       seed=7, common_reward=True, reward_scalarisation="sum", n_agents=3)
    try:
        env.reset()
        length = min(3, horizon)
        for t in range(length):
            np.testing.assert_array_equal(batch["state"][0, t].numpy(), env.get_state())
            np.testing.assert_array_equal(batch["obs"][0, t].numpy(), env.get_obs())
            np.testing.assert_array_equal(batch["avail_actions"][0, t].numpy(), env.get_avail_actions())
            _, reward, term, trunc, info = env.step(batch["actions"][0, t, :, 0].numpy())
            assert batch["reward"][0, t, 0] == reward
            assert bool(batch["terminated"][0, t, 0]) == bool(term or (trunc and as_terminal))
        np.testing.assert_array_equal(batch["state"][0, length].numpy(), env.get_state())
        assert batch["filled"].sum() == 2 * (length + 1)
    finally:
        env.close()


class NoisyModel(TinyModel):
    def get_diagnostic_spec(self):
        return {"objective": "discounted", "collection_horizon": 4,
                "reward_mode": "stochastic", "boundary": "terminal_or_limit"}

    def sample_rewards(self, states, joint_actions, next_states, rng, reward_oracle):
        mean = reward_oracle.evaluate(th.tensor(self.get_policy_inputs()["state"][states]),
                                      th.tensor(joint_actions)).numpy()
        return mean + rng.choice([-4., 4.], size=len(states))


def test_model_sampler_preserves_stochastic_reward_noise():
    args = settings(n_actions=2)
    model = NoisyModel(args, mask_action=False)
    scheme = replay_scheme(3)
    scheme["obs"]["vshape"] = scheme["state"]["vshape"] = 3
    scheme["avail_actions"]["vshape"] = (2,)
    batch = model_batch(model, TinyOracle(), model.get_diagnostic_spec(), np.full((2, 3, 2), .5),
                        40, scheme, "cpu", np.random.default_rng(12))
    valid = (batch["filled"][:, :-1] * batch["filled"][:, 1:]).squeeze(-1).bool()
    expected = TinyOracle().evaluate(batch["state"][:, :-1][valid].double(),
                                     batch["actions"][:, :-1][valid].squeeze(-1))
    residual = batch["reward"][:, :-1][valid].squeeze(-1).double() - expected
    th.testing.assert_close(residual.abs(), th.full_like(residual, 4.))
    assert (residual > 0).any() and (residual < 0).any()


def test_frozen_actual_gradient_matches_training_advantages_and_denominator(monkeypatch):
    args = settings(standardise_rewards=True, standardise_returns=True)
    learner, batch, _ = setup_stagegate(args)
    rewards = batch["reward"][:, :-1]
    learner.rew_ms.update(rewards)
    rewards = (rewards - learner.rew_ms.mean) / th.sqrt(learner.rew_ms.var)
    mask, bootstrap = build_masks(batch)
    mask = mask.repeat(1, 1, 3)
    captured = {}
    learner._pg_diagnostics.pending = True

    def capture(live, before):
        snapshot = copy.copy(live)
        snapshot.mac = copy_mac(live.mac)
        snapshot.critic, snapshot.target_critic = copy.deepcopy(live.critic), copy.deepcopy(live.target_critic)
        snapshot.ret_ms, snapshot.rew_ms = copy.deepcopy(live.ret_ms), copy.deepcopy(live.rew_ms)
        captured.update(snapshot=snapshot, before=before)

    monkeypatch.setattr(learner._pg_diagnostics, "capture_and_run", capture)
    before_critic = copy.deepcopy(learner.critic.state_dict())
    advantages, _ = learner.train_critic_sequential(
        learner.critic, learner.target_critic, batch, rewards.expand(-1, -1, 3),
        mask, bootstrap.expand_as(mask),
    )
    snapshot = captured["snapshot"]
    assert captured["before"].count < snapshot.ret_ms.count
    for key, value in before_critic.items():
        th.testing.assert_close(snapshot.critic.state_dict()[key], value)
    estimates = frozen_estimator_gradients(snapshot, batch, captured["before"], "ActorCriticLearner")
    snapshot.mac.init_hidden(batch.batch_size)
    pi = th.stack([snapshot.mac.forward(batch, t=t) for t in range(batch.max_seq_length - 1)], 1)
    pi = pi.clone()
    pi[mask == 0] = 1
    terms = advantages.detach() * th.log(th.gather(pi, 3, batch["actions"][:, :-1]).squeeze(3) + 1e-10) * mask
    entropy_free_ascent = terms.sum() / mask.sum()
    expected = th.cat([g.reshape(-1) for g in th.autograd.grad(entropy_free_ascent, list(snapshot.mac.parameters()), retain_graph=True)]).numpy()
    np.testing.assert_allclose(estimates["actual"].sum(0), expected, atol=3e-7, rtol=2e-5)
    weights = args.gamma ** th.arange(terms.shape[1])
    aligned = (terms * weights[None, :, None]).sum() / batch.batch_size
    expected = th.cat([g.reshape(-1) for g in th.autograd.grad(aligned, list(snapshot.mac.parameters()))]).numpy()
    np.testing.assert_allclose(estimates["objective_aligned"].sum(0), expected, atol=3e-7, rtol=2e-5)


def assert_nested_equal(first, second):
    if isinstance(first, th.Tensor):
        th.testing.assert_close(first, second, rtol=0, atol=0)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            assert_nested_equal(first[key], second[key])
    elif isinstance(first, (tuple, list)):
        assert len(first) == len(second)
        for a, b in zip(first, second):
            assert_nested_equal(a, b)
    else:
        assert first == second


@pytest.mark.parametrize("learner_type", [ActorCriticLearner, DRMAA2CGTLearner, LearnMAA2CGTLearner])
@pytest.mark.parametrize("normalized", [False, True])
def test_diagnostics_preserve_training_and_log_all_groups(learner_type, normalized):
    th.manual_seed(3)
    args = settings(standardise_returns=normalized,
                    standardise_rewards=normalized and learner_type is not LearnMAA2CGTLearner)
    baseline, batch, _ = setup_stagegate(args, learner_type)
    args_on = copy.deepcopy(args)
    args_on.pg_diagnostics_enabled = True
    measured, _, logger = setup_stagegate(args_on, learner_type)
    measured.mac.agent.load_state_dict(baseline.mac.agent.state_dict())
    measured.critic.load_state_dict(baseline.critic.state_dict())
    measured.target_critic.load_state_dict(baseline.target_critic.state_dict())
    rng_before = th.random.get_rng_state().clone()
    numpy_before = copy.deepcopy(np.random.get_state())
    python_before = random.getstate()
    for step in (8, 100):
        baseline.train(batch, step, 1)
        measured.train(batch, step, 1)
        for first, second in zip(baseline.mac.parameters(), measured.mac.parameters()):
            th.testing.assert_close(first, second, atol=0, rtol=0)
            th.testing.assert_close(first.grad, second.grad, atol=0, rtol=0)
        assert_nested_equal(baseline.mac.hidden_states, measured.mac.hidden_states)
        assert_nested_equal(baseline.critic.state_dict(), measured.critic.state_dict())
        assert_nested_equal(baseline.target_critic.state_dict(), measured.target_critic.state_dict())
        assert_nested_equal(baseline.agent_optimiser.state_dict(), measured.agent_optimiser.state_dict())
        assert_nested_equal(baseline.critic_optimiser.state_dict(), measured.critic_optimiser.state_dict())
        for name in ("ret_ms", "rew_ms"):
            if hasattr(baseline, name):
                assert_nested_equal(vars(getattr(baseline, name)), vars(getattr(measured, name)))
    th.testing.assert_close(th.random.get_rng_state(), rng_before)
    assert np.array_equal(np.random.get_state()[1], numpy_before[1])
    assert random.getstate() == python_before
    metrics = {key: value for key, value, step in logger.events if key.startswith("pg_diagnostics/") and step == 100}
    assert metrics and not any("skipped" in message for message in logger.messages)
    assert not any("/agent_" in key for key, _, _ in logger.events)
    assert not any("/concatenated/" in key for key, _, _ in logger.events)
    assert "pg_diagnostics/task_horizon" not in metrics
    assert "pg_diagnostics/finite_horizon" not in metrics
    assert "pg_diagnostics/reference_return" not in metrics
    assert not any(key.endswith("/reference_norm") for key in metrics)
    for field in ("batches", "episodes_per_batch", "collection_horizon"):
        assert f"pg_diagnostics/{field}" not in metrics
    for version in ("actual", "objective_aligned"):
        for group in ("shared",):
            prefix = f"pg_diagnostics/{version}/{group}"
            mse, bias, variance = [metrics[f"{prefix}/{key}"] for key in ("mse", "bias_norm", "variance")]
            np.testing.assert_allclose(mse, bias ** 2 + .5 * variance, atol=1e-12, rtol=1e-12)
            norm = metrics["pg_diagnostics/reference_gradient_norm"]
            assert metrics[f"{prefix}/normalized_valid"] == 1
            assert metrics[f"{prefix}/mean_gradient_cosine_valid"] == 1
            assert -1 <= metrics[f"{prefix}/mean_gradient_cosine_similarity"] <= 1
            assert metrics[f"{prefix}/mean_gradient_norm_ratio"] >= 0
            projection = metrics[f"{prefix}/normalized_mean_gradient_dot_product"]
            np.testing.assert_allclose(metrics[f"{prefix}/mean_gradient_dot_product"], projection * norm ** 2)
            assert f"{prefix}/mean_gradient_projection_ratio" not in metrics
            np.testing.assert_allclose(projection, metrics[f"{prefix}/mean_gradient_norm_ratio"]
                                       * metrics[f"{prefix}/mean_gradient_cosine_similarity"])
            np.testing.assert_allclose((bias / norm) ** 2,
                                       1 + metrics[f"{prefix}/mean_gradient_norm_ratio"] ** 2 - 2 * projection)
            assert not any(key.startswith(f"{prefix}/batch_") for key in metrics)
            for raw, normalized_key, denominator in (
                    (mse, "normalized_mse", norm ** 2),
                    (bias, "normalized_bias_norm", norm),
                    (variance, "normalized_variance", norm ** 2)):
                np.testing.assert_allclose(metrics[f"{prefix}/{normalized_key}"], raw / denominator)
    assert {step for key, value, step in logger.events if key.startswith("pg_diagnostics/")} == {8, 100}


def test_moments_and_rng_restore_even_on_failure():
    reference = np.array([2., -3.])
    samples = np.array([[1., 2.], [3., -4.], [5., 6.]])
    moments = GradientMoments(reference)
    for sample in samples:
        moments.add(sample)
    metrics = moments.metrics()
    np.testing.assert_allclose(metrics["mse"], ((samples - reference) ** 2).sum(1).mean())
    np.testing.assert_allclose(metrics["variance"], ((samples - samples.mean(0)) ** 2).sum() / 2)
    np.testing.assert_allclose(metrics["bias_norm"], np.linalg.norm(samples.mean(0) - reference))
    reference_norm = np.linalg.norm(reference)
    mean = samples.mean(0)
    np.testing.assert_allclose(metrics["mean_gradient_cosine_similarity"],
                               mean @ reference / np.linalg.norm(mean) / reference_norm)
    np.testing.assert_allclose(metrics["mean_gradient_norm_ratio"], np.linalg.norm(mean) / reference_norm)
    np.testing.assert_allclose(metrics["mean_gradient_dot_product"], mean @ reference)
    np.testing.assert_allclose(metrics["normalized_mean_gradient_dot_product"], mean @ reference / reference_norm ** 2)
    state = th.random.get_rng_state().clone()
    with pytest.raises(RuntimeError):
        with preserve_rng():
            th.rand(4)
            np.random.random()
            random.random()
            raise RuntimeError("sampler failure")
    th.testing.assert_close(th.random.get_rng_state(), state)


def test_normalized_moments_are_scale_invariant_and_preserve_decomposition():
    results = []
    for scale in (1., 0.001, 1000.):
        moments = GradientMoments(np.array([2., -3.]) * scale)
        for sample in np.array([[1., 2.], [3., -4.], [5., 6.]]) * scale:
            moments.add(sample)
        metrics = moments.metrics()
        assert metrics["normalized_valid"] == 1
        values = [metrics[key] for key in ("normalized_mse", "normalized_bias_norm", "normalized_variance")]
        np.testing.assert_allclose(values[0], values[1] ** 2 + 2 / 3 * values[2])
        unscaled_mean = np.array([[1., 2.], [3., -4.], [5., 6.]]).mean(0)
        np.testing.assert_allclose(metrics["mean_gradient_dot_product"],
                                   scale ** 2 * (unscaled_mean @ np.array([2., -3.])))
        results.append(values + [metrics[key] for key in (
            "mean_gradient_cosine_similarity", "mean_gradient_norm_ratio", "normalized_mean_gradient_dot_product")])
    np.testing.assert_allclose(results, np.broadcast_to(results[0], (3, 6)))


@pytest.mark.parametrize("samples,mean_cosine,mean_ratio", [
    ([[2., 0.], [0., 2.]], 1 / np.sqrt(2), np.sqrt(2)),
    ([[1., 0.], [-1., 0.]], None, 0.),
    ([[0., 0.], [2., 0.]], 1., 1.),
    ([[0., 0.], [0., 0.]], None, 0.),
    ([[1e-12, 0.], [1e-12, 0.]], 1., 1e-12),
    ([[-2., 0.], [-2., 0.]], -1., 2.),
    ([[0., 2.], [0., 2.]], 0., 2.),
])
def test_gradient_direction_and_magnitude_with_cancellation_and_zero_gradients(
        samples, mean_cosine, mean_ratio):
    moments = GradientMoments([1., 0.])
    for sample in samples:
        moments.add(sample)
    metrics = moments.metrics()
    assert metrics["mean_gradient_cosine_valid"] == int(mean_cosine is not None)
    if mean_cosine is None:
        assert "mean_gradient_cosine_similarity" not in metrics
    else:
        np.testing.assert_allclose(metrics["mean_gradient_cosine_similarity"], mean_cosine, atol=1e-15)
    np.testing.assert_allclose(metrics["mean_gradient_norm_ratio"], mean_ratio)
    np.testing.assert_allclose(metrics["mean_gradient_dot_product"], np.asarray(samples).mean(0)[0])
    np.testing.assert_allclose(metrics["normalized_mean_gradient_dot_product"], np.asarray(samples).mean(0)[0])


@pytest.mark.parametrize("norm,threshold,valid", [(0., 1e-8, False), (1e-9, 1e-8, False),
                                                (1e-8, 1e-8, True), (1e-7, 1e-6, False)])
def test_near_zero_reference_omits_only_normalized_ratios(norm, threshold, valid):
    moments = GradientMoments([norm])
    moments.add([1.])
    moments.add([2.])
    metrics = moments.metrics(threshold)
    assert metrics["normalized_valid"] == int(valid)
    assert {"mse", "bias_norm", "variance", "mean_gradient_dot_product"} <= metrics.keys()
    np.testing.assert_allclose(metrics["mean_gradient_dot_product"], 1.5 * norm)
    assert "reference_norm" not in metrics
    for key in ("normalized_mse", "normalized_bias_norm", "normalized_variance",
                "mean_gradient_cosine_similarity", "mean_gradient_norm_ratio", "normalized_mean_gradient_dot_product"):
        assert (key in metrics) == valid
    assert metrics["mean_gradient_cosine_valid"] == int(valid)
    assert all(np.isfinite(value) for value in metrics.values())


@pytest.mark.parametrize("override", [{"pg_diagnostics_batches": 1}, {"pg_diagnostics_interval": 0},
                                     {"pg_diagnostics_reference_norm_min": 0},
                                     {"pg_diagnostics_reference_norm_min": -1},
                                     {"pg_diagnostics_reference_norm_min": float("nan")},
                                     {"pg_diagnostics_reference_norm_min": float("inf")}])
def test_invalid_configuration(override):
    args = settings(pg_diagnostics_enabled=True)
    for name, value in override.items():
        setattr(args, name, value)
    with pytest.raises(ValueError):
        PolicyGradientDiagnostics(args, RecordingLogger())


def test_unsupported_models_skip_once_and_disabled_diagnostics_are_noop():
    args = settings(pg_diagnostics_enabled=True)
    args.dynamics_adapter = None
    learner, batch, logger = setup_stagegate(args)
    learner.train(batch, 1, 1)
    learner.train(batch, 100, 1)
    assert sum("skipped" in message for message in logger.messages) == 1
    assert not any(key.startswith("pg_diagnostics/") for key, value, step in logger.events)


def test_missing_stochastic_reward_sampler_skips_instead_of_using_mean(monkeypatch):
    from utils.dynamics_adapters import REGISTRY as models
    from utils.reward_oracles import REGISTRY as oracles
    args = settings(n_actions=2, pg_diagnostics_enabled=True)
    args.dynamics_adapter, args.ground_truth_reward_oracle = "noise_test", "tiny_test"
    monkeypatch.setitem(models, "noise_test", lambda args: NoisyModel(args, mask_action=False))
    monkeypatch.setitem(oracles, "tiny_test", lambda args: TinyOracle())
    model = NoisyModel(args, mask_action=False)
    scheme = replay_scheme(3)
    scheme["obs"]["vshape"] = scheme["state"]["vshape"] = 3
    scheme["avail_actions"]["vshape"] = (2,)
    batch = model_batch(model, TinyOracle(), model.get_diagnostic_spec(), np.full((2, 3, 2), .5),
                        2, scheme, "cpu", np.random.default_rng(1))
    monkeypatch.setattr(NoisyModel, "sample_rewards", TabularDynamicsAdapter.sample_rewards)
    logger = RecordingLogger()
    learner = ActorCriticLearner(BasicMAC(scheme, {"agents": 3}, args), scheme, logger, args)
    learner.train(batch, 8, 1)
    assert any("matching diagnostic sampler" in message for message in logger.messages)
    assert not any(name.startswith("pg_diagnostics/") for name, value, step in logger.events)


def test_schedule_skips_missed_intervals_and_validates_input_contract():
    args = settings(pg_diagnostics_enabled=True, pg_diagnostics_initial=False)
    learner, batch, logger = setup_stagegate(args)
    learner.train(batch, 99, 1)
    assert not any(name.startswith("pg_diagnostics/") for name, value, step in logger.events)
    learner.train(batch, 250, 1)
    assert learner._pg_diagnostics.next_step == 300
    learner.train(batch, 251, 1)
    assert {step for name, value, step in logger.events if name.startswith("pg_diagnostics/")} == {250}
    # A lying observation table must not quietly enable exact diagnostics.
    learner._pg_diagnostics.next_step = 252
    batch["obs"][0, 0, 0, 0] += .25
    learner._pg_diagnostics.begin_update(learner, batch, 252)
    assert not learner._pg_diagnostics.enabled
    assert any("encoding does not match" in message for message in logger.messages)


@pytest.mark.parametrize("bad_spec", [None, {"objective": "unknown"},
                                     {"objective": "discounted", "collection_horizon": 999}])
def test_missing_or_incompatible_sampling_semantics_skip(bad_spec, monkeypatch):
    learner, batch, logger = setup_stagegate(settings(pg_diagnostics_enabled=True))
    monkeypatch.setattr(StageGateMMDPDynamicsAdapter, "get_diagnostic_spec", lambda self: bad_spec)
    learner.train(batch, 8, 1)
    assert not learner._pg_diagnostics.enabled
    assert sum("skipped" in message for message in logger.messages) == 1
    assert not any(name.startswith("pg_diagnostics/") for name, value, step in logger.events)


def test_diagnostic_batch_size_is_learner_batch_size_not_rollout_threads(monkeypatch):
    import utils.pg_diagnostics as diagnostics
    learner, batch, logger = setup_stagegate(settings(pg_diagnostics_enabled=True,
                                                     batch_size=3, batch_size_run=1))
    sampled_sizes = []
    original = diagnostics.model_batch

    def record_batch(*args, **kwargs):
        sampled = original(*args, **kwargs)
        sampled_sizes.append(sampled.batch_size)
        return sampled

    monkeypatch.setattr(diagnostics, "model_batch", record_batch)
    learner.train(batch, 8, 1)
    assert sampled_sizes == [3] * learner._pg_diagnostics.batches


def test_wandb_final_buffer_includes_diagnostic_scalars():
    from utils.logging import Logger as RealLogger
    events = []
    logger = RealLogger(SimpleNamespace())
    logger.use_wandb = True
    logger.wandb_current_t, logger.wandb_current_data = -1, {}
    logger.wandb = SimpleNamespace(log=lambda values, step: events.append((dict(values), step)), finish=lambda: None)
    logger.log_stat("pg_diagnostics/actual/shared/mse", .5, 100, to_sacred=False)
    logger.finish()
    assert events == [({"pg_diagnostics/actual/shared/mse": .5}, 100)]


@pytest.mark.skipif(not th.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_diagnostics_restore_rng_and_preserve_training():
    args = settings(use_cuda=True)
    plain, batch, _ = setup_stagegate(args)
    measured, _, logger = setup_stagegate(settings(use_cuda=True, pg_diagnostics_enabled=True))
    measured.mac.agent.load_state_dict(plain.mac.agent.state_dict())
    measured.critic.load_state_dict(plain.critic.state_dict())
    measured.target_critic.load_state_dict(plain.target_critic.state_dict())
    plain.cuda()
    measured.cuda()
    batch.to("cuda")
    rng = th.cuda.get_rng_state_all()
    plain.train(batch, 8, 1)
    measured.train(batch, 8, 1)
    for first, second in zip(plain.mac.parameters(), measured.mac.parameters()):
        th.testing.assert_close(first, second, rtol=0, atol=0)
    for first, second in zip(rng, th.cuda.get_rng_state_all()):
        th.testing.assert_close(first, second)
    assert "pg_diagnostics/actual/shared/mse" in logger.stats
