"""Specification checks for exact reduction, PBRS boundaries, and integration."""

from itertools import product
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch as th

from components.episode_buffer import EpisodeBatch
from components.transforms import OneHot
from controllers.basic_controller import BasicMAC
from learners.actor_critic_learner import ActorCriticLearner
from learners.learnmaa2c_gt_learner import (
    LearnMAA2CGTLearner, transition_mask,
)
from utils.dynamics_adapters import (
    FullEnumerationDynamicsAdapter, StageGateMMDPDynamicsAdapter, TabularDynamicsAdapter,
)
from utils.learnability_pbrs import LearnabilityPotentialSolver
from utils.reward_oracles.stage_gate_mmdp import StageGateMMDPRewardOracle


def arguments(n=3, scalarisation="sum", **overrides):
    args = dict(
        n_agents=n, n_actions=n, reward_scalarisation=scalarisation,
        env="gymma", env_args={"key": "StageGateMMDP-v0", "n_agents": n,
                              "time_limit": 4, "pretrained_wrapper": None, "seed": 7},
        common_reward=True, use_rnn=False, obs_last_action=False,
        standardise_rewards=False, standardise_returns=False,
        mac="basic_mac", agent="rnn", agent_output_type="pi_logits",
        mask_before_softmax=True, action_selector="soft_policies", critic_type="cv_critic",
        obs_individual_obs=False, obs_agent_id=True, hidden_dim=16, use_cuda=False,
        lr=0.0007, gamma=0.9, q_nstep=3, add_value_last_step=True,
        grad_norm_clip=10, entropy_coef=0.01, target_update_interval_or_tau=0.01,
        learner_log_interval=1, ground_truth_reward_oracle="stage_gate_mmdp",
        dynamics_adapter="stage_gate_mmdp", dynamics_model="stage_gate_mmdp",
        gep_eps=1e-6, gep_scale_tol=1e-8, gep_signal_tol=1e-10,
        gep_print_first_update=False, tabular_max_rows=4096,
        pg_diagnostics_enabled=False,
        batch_size_run=2, device="cpu", test_nepisode=2, runner_log_interval=1,
        render=False, test_greedy=False, runner="parallel",
    )
    args.update(overrides)
    return NS(**args)


class Logger:
    def __init__(self):
        self.stats = {}
        self.console_logger = NS(error=lambda message: None, info=lambda message: None)

    def log_stat(self, name, value, t):
        self.stats[name] = value


def replay_scheme(n):
    return {
        "state": {"vshape": n * (n + 1)},
        "obs": {"vshape": n + 1, "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {"vshape": (n,), "group": "agents", "dtype": th.int},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
    }


class CountingOracle(StageGateMMDPRewardOracle):
    def __init__(self, args):
        super().__init__(args)
        self.calls = 0

    def evaluate(self, states, actions):
        self.calls += 1
        return super().evaluate(states, actions)


@pytest.mark.parametrize("scalarisation", ["sum", "mean"])
@pytest.mark.parametrize("policy_kind", ["random", "uniform", "deterministic"])
def test_stagegate_reduced_matches_full(scalarisation, policy_kind):
    args = arguments(scalarisation=scalarisation)
    reduced = StageGateMMDPDynamicsAdapter(args)
    full = FullEnumerationDynamicsAdapter(args, reduced)
    oracle = CountingOracle(args)
    solver = LearnabilityPotentialSolver(reduced, oracle, args.gamma)
    full_solver = LearnabilityPotentialSolver(full, oracle, args.gamma)
    assert oracle.calls == 2
    assert solver.P.shape == (9, 3)
    assert full_solver.P.shape == (81, 3)
    policy = np.random.default_rng(19).uniform(0.1, 1, (3, 3, 3))
    if policy_kind == "deterministic":
        policy[:] = np.eye(3)[None, :, :]
    elif policy_kind == "uniform":
        policy[:] = 1.0
    solution = solver.solve(policy)
    reference = full_solver.solve(policy)
    for actual, expected in (
        (solution.matrices.state_occupancy, reference.matrices.state_occupancy),
        (solution.matrices.state_transition, reference.matrices.state_transition),
        (solution.matrices.numerator, reference.matrices.numerator),
        (solution.matrices.denominator, reference.matrices.denominator),
        (solution.phi[:, :3], reference.phi[:, :3]),
        (solution.phi, reference.phi),
    ):
        assert np.allclose(actual, expected, atol=1e-12)
    np.testing.assert_array_equal(solution.fallback, reference.fallback)
    assert oracle.calls == 2  # No oracle queries during updates.
    assert np.all(solution.phi[:, 3] == 0)
    assert solution.matrices.action_occupancy.shape == (9, 1)
    d = solution.matrices.state_occupancy
    assert np.allclose(d, (1 - args.gamma) * solver.rho
                       + args.gamma * solution.matrices.state_transition.T @ d, atol=1e-12)
    assert d.sum() < 1  # Transient occupancy is deliberately not renormalized.
    assert np.array_equal(solver.L_tilde[:, :-1], args.gamma * solver.P - solver.E)
    expected_reward = np.zeros((9, 1))
    expected_reward[8, 0] = 3 if scalarisation == "sum" else 1
    assert np.array_equal(solver.r_mmdp, expected_reward)
    # The reconstructed affine vector satisfies the actual regularized GEP.
    for agent in range(3):
        if solution.fallback[agent]:
            continue
        x = np.append(solution.phi[agent, :3], 1.0)
        a, b = solution.matrices.numerator[agent], solution.matrices.denominator[agent]
        left = a @ x
        right = solution.eigenvalues[agent] * (b + args.gep_eps * np.eye(4)) @ x
        np.testing.assert_allclose(left, right, atol=1e-10)


def test_stagegate_scalability_and_guard():
    args = arguments(n=16)
    model = StageGateMMDPDynamicsAdapter(args)
    solver = LearnabilityPotentialSolver(model, CountingOracle(args), args.gamma)
    assert solver.P.shape == (256, 16)
    result = solver.solve(np.ones((16, 16, 16)))
    assert result.phi.shape == (16, 17)
    assert np.isfinite(result.phi).all()
    with pytest.raises(ValueError, match="exceeding tabular_max_rows"):
        FullEnumerationDynamicsAdapter(args, model).get_effective_action_rows()


class TinyModel(TabularDynamicsAdapter):
    """Stochastic multi-active model, non-last terminal, permuted S_nt, empty active set."""
    def __init__(self, args, mask_action=True):
        super().__init__(args)
        self.mask_action = mask_action

    def get_num_states(self):
        return 3

    def get_non_terminal_states(self):
        return [2, 0]

    def get_terminal_state(self):
        return 1

    def get_initial_state_distribution(self):
        return np.array([[0.75], [0.25]])

    def get_active_agents_per_state(self):
        return {2: [2, 0], 0: []}

    def get_policy_inputs(self):
        obs = np.repeat(np.eye(3)[:, None, :], 3, axis=1)
        masks = np.ones((3, 3, 2), dtype=int)
        if self.mask_action:
            masks[2, 0, 1] = 0
        return {"state": np.eye(3), "obs": obs, "avail_actions": masks}

    def get_transition_probabilities(self, states, actions):
        result = np.zeros((len(states), 3))
        for k, (s, a) in enumerate(zip(states, actions)):
            if s == 2:
                result[k] = [0.2 + 0.1 * a[0], 0.2 + 0.1 * a[2], 0.6 - 0.1 * (a[0] + a[2])]
            else:
                result[k] = [0.5, 0.5, 0]
        return result

    def states_to_indices(self, states):
        return states.argmax(dim=-1)


class TinyOracle:
    def evaluate(self, states, actions):
        return th.where(states.argmax(-1) == 2,
                        actions[:, 0].double() + 2 * actions[:, 2].double(), 0.5)


@pytest.mark.parametrize("full", [False, True])
def test_vectorized_state_action_row_lookup(full):
    args = arguments(n_actions=2)
    model = TinyModel(args, mask_action=False)
    if full:
        model = FullEnumerationDynamicsAdapter(args, model)
    rows = model.get_effective_action_rows()
    states = th.tensor(rows.state_indices)
    actions = th.tensor(rows.joint_actions)
    expected = th.arange(len(states))
    th.testing.assert_close(model.state_actions_to_row_indices(states, actions), expected)
    # Preserve arbitrary leading dimensions, permuted states and active-agent order.
    indices = th.tensor([[len(states) - 1, 0], [1, 0]])
    th.testing.assert_close(model.state_actions_to_row_indices(states[indices], actions[indices]), indices)
    if not full:
        actions[:, 1] = 1  # Agent 1 is inactive everywhere.
        actions[states == 0] = 1  # Empty active set maps every joint action to its one row.
        th.testing.assert_close(model.state_actions_to_row_indices(states, actions), expected)
    assert model.state_actions_to_row_indices(states[:0], actions[:0]).shape == (0,)
    for invalid_state in (-1, model.get_num_states(), model.get_terminal_state()):
        with pytest.raises(ValueError):
            model.state_actions_to_row_indices(th.tensor([invalid_state]), actions[:1])
    with pytest.raises(ValueError, match="integer"):
        model.state_actions_to_row_indices(states.float(), actions)
    with pytest.raises(ValueError, match="shape"):
        model.state_actions_to_row_indices(states, actions[:, :-1])
    with pytest.raises(ValueError, match="Action indices"):
        model.state_actions_to_row_indices(states, th.full_like(actions, model.n_actions))


@pytest.mark.parametrize("full", [False, True])
def test_expected_potential_matches_deterministic_stagegate_to_machine_precision(full):
    args = arguments()
    model = StageGateMMDPDynamicsAdapter(args)
    if full:
        model = FullEnumerationDynamicsAdapter(args, model)
    solver = LearnabilityPotentialSolver(model, CountingOracle(args), args.gamma)
    rows = model.get_effective_action_rows()
    phi = np.random.default_rng(4).normal(size=(3, 4))
    phi[:, model.get_terminal_state()] = 0
    successors = model.get_transition_probabilities(rows.state_indices, rows.joint_actions).argmax(-1)
    terminated = successors == model.get_terminal_state()
    sampled = args.gamma * phi[:, successors].T * (1 - terminated[:, None]) - phi[:, rows.state_indices].T
    indices = model.state_actions_to_row_indices(th.tensor(rows.state_indices), th.tensor(rows.joint_actions))
    exact = (solver.L @ phi[:, model.get_non_terminal_states()].T)[indices.numpy()]
    np.testing.assert_allclose(exact, sampled, atol=8 * np.finfo(float).eps, rtol=8 * np.finfo(float).eps)


def test_shaped_rewards_use_exact_stochastic_expectation_not_realized_successor():
    args = arguments(n_actions=2)
    model = TinyModel(args, mask_action=False)
    solver = LearnabilityPotentialSolver(model, TinyOracle(), args.gamma)
    learner = LearnMAA2CGTLearner.__new__(LearnMAA2CGTLearner)
    learner.args, learner.adapter, learner.potential_solver = args, model, solver
    learner.n_agents = 3
    learner.Phi = th.tensor([[2., 0., 5.], [-1., 0., 4.], [1., 0., -2.]], dtype=th.float64)
    scheme = replay_scheme(3)
    scheme["state"]["vshape"] = 3
    scheme["obs"]["vshape"] = 3
    scheme["avail_actions"]["vshape"] = (2,)
    scheme["reward"]["dtype"] = th.float64
    batch = EpisodeBatch(scheme, {"agents": 3}, 2, 2)
    inputs = model.get_policy_inputs()
    # Same (s,a), two possible sampled successors: non-terminal and terminal.
    stages = np.array([[2, 0], [2, 1]])
    batch.update({name: th.as_tensor(table[stages]) for name, table in inputs.items()})
    actions = th.tensor([[[[1], [0], [1]]], [[[1], [0], [1]]]])
    batch.update({"actions": actions, "reward": th.full((2, 1, 1), 7., dtype=th.float64),
                  "terminated": th.tensor([[[0]], [[1]]], dtype=th.uint8)}, ts=slice(0, 1), mark_filled=False)
    shaped = learner._shaped_rewards(batch, transition_mask(batch))
    probabilities = model.get_transition_probabilities(np.array([2]), actions[:, 0, :, 0].numpy()[:1])[0]
    expectation = th.tensor(probabilities) @ learner.Phi.T
    expected = 7 + args.gamma * expectation - learner.Phi[:, 2]
    th.testing.assert_close(shaped[:, 0], expected.expand(2, -1), atol=2e-15, rtol=2e-15)
    sampled = 7 + args.gamma * learner.Phi[:, [0, 1]].T - learner.Phi[:, 2]
    assert not th.allclose(shaped[:, 0], sampled)
    # Changing the sampled outcomes cannot change the model-expected reward.
    batch["state"][:, 1] = batch["state"][:, 1].flip(0)
    batch["terminated"][:, 0] = batch["terminated"][:, 0].flip(0)
    th.testing.assert_close(learner._shaped_rewards(batch, transition_mask(batch)), shaped)


def direct_variance_blocks(model, state, agent, policy, occupancy):
    """Evaluate the original nested expectations, then project to effective rows."""
    active = model.get_active_agents_per_state()[state]
    effective = list(product(range(model.n_actions), repeat=len(active)))
    row_of = {a: k for k, a in enumerate(effective)}
    actions = list(product(range(model.n_actions), repeat=model.n_agents))
    others = [j for j in range(model.n_agents) if j != agent]
    signal = np.zeros((len(effective), len(effective)))
    noise = np.zeros_like(signal)

    def add(matrix, a, b, weight):
        delta = np.zeros(len(effective))
        delta[row_of[tuple(a[j] for j in active)]] += 1
        delta[row_of[tuple(b[j] for j in active)]] -= 1
        matrix += weight * np.outer(delta, delta)

    for a in actions:
        weight = occupancy * np.prod([policy[j, a[j]] for j in range(model.n_agents)])
        for alternative in range(model.n_actions):
            b = list(a)
            b[agent] = alternative
            add(signal, a, b, weight * policy[agent, alternative])
        for alternatives in product(range(model.n_actions), repeat=len(others)):
            b = list(a)
            for j, action in zip(others, alternatives):
                b[j] = action
            probability = np.prod([policy[j, action] for j, action in zip(others, alternatives)])
            add(noise, a, b, weight * probability)
    return signal, noise


@pytest.mark.parametrize("mask_action", [False, True])
def test_general_blocks_against_nested_expectations(mask_action):
    args = arguments(n_actions=2)
    model = TinyModel(args, mask_action)
    solver = LearnabilityPotentialSolver(model, TinyOracle(), 0.95)
    raw_policy = np.random.default_rng(2).uniform(0.1, 1, (2, 3, 2))
    policy = solver.normalize_policy(raw_policy)
    assert (policy[0, 0, 1] == 0) == mask_action
    matrices = solver.compute_matrices(raw_policy)
    for position, state in enumerate(model.get_non_terminal_states()):
        for agent in range(3):
            actual = solver.variance_blocks(position, agent, policy, matrices.effective_policy,
                                            matrices.state_occupancy)
            expected = direct_variance_blocks(model, state, agent, policy[position],
                                               matrices.state_occupancy[position, 0])
            for a, b in zip(actual, expected):
                np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
    full_solver = LearnabilityPotentialSolver(FullEnumerationDynamicsAdapter(args, model), TinyOracle(), 0.95)
    reduced, full = solver.solve(raw_policy), full_solver.solve(raw_policy)
    np.testing.assert_allclose(reduced.matrices.numerator, full.matrices.numerator, atol=1e-12)
    np.testing.assert_allclose(reduced.matrices.denominator, full.matrices.denominator, atol=1e-12)
    # A zero signal has a degenerate maximum eigenspace; the specification
    # intentionally selects eigh's last eigenvector without a tie-break rule.
    nondegenerate = np.linalg.norm(reduced.matrices.numerator, axis=(1, 2)) > 1e-12
    # General GEP conditioning can amplify roundoff in structurally zero entries.
    # The required StageGate comparison above retains its specified 1e-12 tolerance.
    np.testing.assert_allclose(reduced.phi[nondegenerate], full.phi[nondegenerate], atol=1e-10)
    assert np.all(reduced.phi[:, 1] == 0)


@pytest.mark.parametrize("failure", ["scale", "nan", "exception", "scaled_overflow"])
def test_solver_zero_fallback(monkeypatch, capsys, failure):
    import utils.learnability_pbrs as module
    args = arguments()
    solver = LearnabilityPotentialSolver(StageGateMMDPDynamicsAdapter(args), CountingOracle(args), args.gamma)

    def failing_eigh(a, b):
        if failure == "exception":
            raise np.linalg.LinAlgError("synthetic failure")
        vectors = np.eye(a.shape[0])
        if failure == "scale":
            vectors[-1, -1] = 1e-10
        elif failure == "nan":
            vectors[0, -1] = np.nan
        else:
            vectors[0, -1] = np.finfo(float).max
            vectors[-1, -1] = 0.1
        return np.ones(a.shape[0]), vectors

    monkeypatch.setattr(module, "eigh", failing_eigh)
    with np.errstate(over="ignore"):
        result = solver.solve(np.ones((3, 3, 3)))
    assert result.fallback.all()
    assert not result.phi.any()
    output = capsys.readouterr().out
    assert output.count("[LearnMAA2C-GT WARNING]") == 3
    assert "Agent 2" in output and "zero potential" in output


@pytest.mark.parametrize("parameter,value", [("gamma", 1), ("gep_eps", 0), ("gep_scale_tol", np.nan),
                                             ("gep_signal_tol", -1), ("gep_signal_tol", np.nan)])
def test_invalid_solver_settings(parameter, value):
    args = arguments()
    settings = dict(gamma=0.9, gep_eps=1e-6, gep_scale_tol=1e-8)
    settings[parameter] = value
    with pytest.raises(ValueError, match=parameter):
        LearnabilityPotentialSolver(StageGateMMDPDynamicsAdapter(args), CountingOracle(args), **settings)


def test_zero_signal_is_explicit_and_skips_eigensolver(monkeypatch):
    import utils.learnability_pbrs as module
    args = arguments()
    solver = LearnabilityPotentialSolver(StageGateMMDPDynamicsAdapter(args), CountingOracle(args), args.gamma)
    policy = np.full((3, 3, 3), 1 / 3)
    policy[0, 0] = [0., .5, .5]  # Later stages are unreachable; all row differences vanish.

    def unexpected_solve(*args):
        pytest.fail("zero signal must not be sent to eigh")

    monkeypatch.setattr(module, "eigh", unexpected_solve)
    solution = solver.solve(policy)
    assert solution.fallback.all()
    assert not solution.phi.any()
    assert np.isnan(solution.eigenvalues).all()
    assert all(d["status"] == "zero_signal" for d in solution.diagnostics)


def test_signal_guard_rejects_noise_dominated_selected_direction(monkeypatch):
    args = arguments()
    solver = LearnabilityPotentialSolver(StageGateMMDPDynamicsAdapter(args), CountingOracle(args), args.gamma)
    matrices = solver.compute_matrices(np.ones((3, 3, 3)))
    # The nullspace noise has the largest regularized eigenvalue despite a
    # different direction having a meaningful signal and a nonzero affine entry.
    numerator = np.tile(np.diag([1e-12, 0., 0., 1e-4]), (3, 1, 1))
    denominator = np.tile(np.diag([0., 1., 1., 1e6]), (3, 1, 1))
    matrices = replace(matrices, numerator=numerator, denominator=denominator,
                       signal_scale=np.ones(3))
    monkeypatch.setattr(solver, "compute_matrices", lambda policy: matrices)
    solution = solver.solve(None)
    assert solution.fallback.all()
    assert all(d["status"] == "unresolved_direction_signal" for d in solution.diagnostics)
    assert all(d["lambda_max"] > 0 for d in solution.diagnostics)
    assert not solution.phi.any()


def test_absolute_floor_and_roundoff_reference(monkeypatch):
    args = arguments()
    solver = LearnabilityPotentialSolver(StageGateMMDPDynamicsAdapter(args), CountingOracle(args), args.gamma)
    template = solver.compute_matrices(np.ones((3, 3, 3)))
    numerator = np.tile(np.diag([0., 0., 0., 1e-12]), (3, 1, 1))
    matrices = replace(template, numerator=numerator, denominator=np.zeros_like(numerator),
                       signal_scale=np.full(3, 1e-12))
    monkeypatch.setattr(solver, "compute_matrices", lambda policy: matrices)
    assert solver.solve(None).fallback.all()  # Below the configured absolute floor.
    solver.gep_signal_tol = 0
    solution = solver.solve(None)
    assert not solution.fallback.any()  # Small but resolved signal can be retained.
    assert all(np.isinf(d["shaped_quotient"]) for d in solution.diagnostics)
    assert all(np.isfinite(d["shaped_regularized_quotient"]) for d in solution.diagnostics)
    # Cancellation against large assembly terms is unresolved even above the
    # disabled absolute floor; comparing A only to its own norm would miss this.
    matrices = replace(matrices, signal_scale=np.full(3, 1e6))
    assert solver.solve(None).fallback.all()


@pytest.mark.parametrize("factor", [1e-3, 1., 1e8])
def test_signal_guard_scaling_above_absolute_floor(factor, monkeypatch):
    args = arguments()
    solver = LearnabilityPotentialSolver(StageGateMMDPDynamicsAdapter(args), CountingOracle(args), args.gamma)
    matrices = solver.compute_matrices(np.ones((3, 3, 3)))
    scaled = replace(matrices, numerator=matrices.numerator * factor,
                     denominator=matrices.denominator * factor,
                     signal_scale=matrices.signal_scale * factor)
    monkeypatch.setattr(solver, "compute_matrices", lambda policy: scaled)
    solution = solver.solve(None)
    assert not solution.fallback.any()
    for d in solution.diagnostics:
        assert d["direction_signal"] > d["signal_threshold"]
        assert d["relative_residual"] < 1e-12
        # At extreme scaling, fixed eps makes B + eps I ill-conditioned.
        # The raw eigenvalue and evaluated quotient then need not agree to 1e-6.
        if factor <= 1:
            np.testing.assert_allclose(d["shaped_regularized_quotient"], d["lambda_max"], rtol=1e-6)


@pytest.mark.parametrize("factor", [1e-3, 1e3])
def test_guard_reward_scale_and_reduced_full_agreement(factor):
    args = arguments()
    model = StageGateMMDPDynamicsAdapter(args)
    reduced = LearnabilityPotentialSolver(model, CountingOracle(args), args.gamma)
    full = LearnabilityPotentialSolver(FullEnumerationDynamicsAdapter(args, model), CountingOracle(args), args.gamma)
    for solver in (reduced, full):
        solver.L_tilde[:, -1] *= factor
    policy = np.ones((3, 3, 3))
    a, b = reduced.solve(policy), full.solve(policy)
    np.testing.assert_array_equal(a.fallback, b.fallback)
    assert not a.fallback.any()
    np.testing.assert_allclose(a.matrices.numerator, b.matrices.numerator, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(a.phi, b.phi, rtol=1e-6, atol=1e-6)


def mixed_batch(args):
    model = StageGateMMDPDynamicsAdapter(args)
    inputs = model.get_policy_inputs()
    batch = EpisodeBatch(replay_scheme(3), {"agents": 3}, 3, 5)
    # True terminal after three steps; truncation after two; truncation after four.
    for episode, stages in enumerate(([0, 1, 2, 3], [0, 1, 1], [0, 0, 1, 2, 2])):
        length = len(stages) - 1
        for t, stage in enumerate(stages):
            batch.update({name: th.as_tensor(values[stage]).reshape(1, 1, *values.shape[1:])
                          for name, values in inputs.items()}, bs=slice(episode, episode + 1), ts=t)
        terminal = th.zeros(1, length, 1, dtype=th.uint8)
        terminal[0, -1, 0] = int(episode == 0)
        rewards = th.zeros(1, length, 1)
        rewards[0, -1, 0] = 3 if episode == 0 else 0
        actions = th.zeros(1, length, args.n_agents, 1, dtype=th.long)
        for t, (current, following) in enumerate(zip(stages[:-1], stages[1:])):
            actions[0, t, current, 0] = current if following == current + 1 else (current + 1) % args.n_actions
        batch.update({"terminated": terminal, "reward": rewards, "actions": actions},
                     bs=slice(episode, episode + 1), ts=slice(0, length), mark_filled=False)
    return batch


def test_shaping_terminal_truncation_padding_and_telescoping():
    args = arguments()
    batch = mixed_batch(args)
    learner = LearnMAA2CGTLearner(BasicMAC(batch.scheme, {"agents": 3}, args), batch.scheme, Logger(), args)
    learner.Phi = th.tensor([[2., 3., 5., 0.], [-1., 4., 2., 0.], [0., 1., -2., 0.]])
    mask = transition_mask(batch)
    # Vanilla masks count the shorter truncation's final observation as a row.
    assert mask.squeeze(-1).sum(dim=1).tolist() == [3, 3, 4]
    shaped = learner._shaped_rewards(batch, mask)
    th.testing.assert_close(shaped[0, 2], 3 - learner.Phi[:, 2])
    th.testing.assert_close(shaped[1, 1], (args.gamma - 1) * learner.Phi[:, 1])
    assert not shaped[~mask.squeeze(-1).bool()].any()
    assert not shaped[1, 2].any()  # No PBRS lookup on the fictitious padded transition.
    # Check the PBRS identity on actual transitions, separately from critic bugs.
    for b, length in enumerate([3, 2, 4]):
        discounts = args.gamma ** th.arange(length, dtype=th.float32)
        difference = shaped[b, :length] - batch["reward"][b, :length]
        total = (difference * discounts[:, None]).sum(dim=0)
        following = learner.adapter.states_to_indices(batch["state"][b, length:length + 1]).item()
        expected = -learner.Phi[:, 0] + args.gamma ** length * learner.Phi[:, following]
        th.testing.assert_close(total, expected, atol=2e-6, rtol=1e-6)


def test_inherited_targets_and_masks_preserve_vanilla_boundaries():
    assert LearnMAA2CGTLearner.train_critic_sequential is ActorCriticLearner.train_critic_sequential
    assert LearnMAA2CGTLearner.nstep_returns is ActorCriticLearner.nstep_returns
    batch = mixed_batch(arguments())
    expected_mask = batch["filled"][:, :-1].float()
    expected_mask[:, 1:] *= 1 - batch["terminated"][:, :-1][:, :-1].float()
    th.testing.assert_close(transition_mask(batch), expected_mask)
    learner = ActorCriticLearner.__new__(ActorCriticLearner)
    learner.args = arguments(gamma=0.9)
    rewards = th.tensor([0., 0., 1.]).view(1, 3, 1)
    values = th.tensor([0., 0., 0., 10.]).view(1, 4, 1)
    # This intentional baseline limitation also affects true terminal successors.
    targets = learner.nstep_returns(rewards, th.ones_like(rewards), values, 5)
    th.testing.assert_close(targets.flatten(), th.tensor([8.1, 9., 10.]))
    # A shorter collection cutoff is not bootstrapped by the legacy helper.
    rewards = th.zeros(1, 4, 1)
    mask = th.tensor([1., 1., 0., 0.]).view(1, 4, 1)
    values = th.tensor([0., 0., 10., 0., 0.]).view(1, 5, 1)
    assert not learner.nstep_returns(rewards, mask, values, 5).any()
    # A cutoff at the global batch end does retain the bootstrap.
    targets = learner.nstep_returns(th.zeros(1, 3, 1), th.ones(1, 3, 1),
                                    th.tensor([0., 0., 0., 10.]).view(1, 4, 1), 5)
    th.testing.assert_close(targets.flatten(), th.tensor([7.29, 8.1, 9.]))


@pytest.mark.parametrize("setting,value", [("use_rnn", True), ("obs_last_action", True),
                                           ("standardise_rewards", True), ("common_reward", False)])
def test_incompatible_policy_or_reward_settings(setting, value):
    args = arguments(**{setting: value})
    with pytest.raises(ValueError, match=setting):
        LearnMAA2CGTLearner(None, replay_scheme(3), Logger(), args)


@pytest.mark.parametrize("interval,standardise_returns", [(0.01, False), (2, True)])
def test_train_and_checkpoint_roundtrip(tmp_path, interval, standardise_returns):
    args = arguments(target_update_interval_or_tau=interval, standardise_returns=standardise_returns)
    batch = mixed_batch(args)
    mac = BasicMAC(batch.scheme, {"agents": 3}, args)
    logger = Logger()
    learner = LearnMAA2CGTLearner(mac, batch.scheme, logger, args)
    previous_hidden = th.ones(1)
    mac.hidden_states = previous_hidden
    tabular = learner._tabular_policy()
    assert mac.hidden_states is previous_hidden
    assert tabular.shape == (3, 3, 3)
    assert np.allclose(tabular.sum(-1), 1)
    actor_before = [p.detach().clone() for p in mac.parameters()]
    critic_before = [p.detach().clone() for p in learner.critic.parameters()]
    learner.train(batch, 1, 1)
    assert any(not th.equal(a, b) for a, b in zip(actor_before, mac.parameters()))
    assert any(not th.equal(a, b) for a, b in zip(critic_before, learner.critic.parameters()))
    assert all(np.isfinite(value) for value in logger.stats.values())
    assert learner.Phi.shape == (3, 4)
    if interval == 2:
        learner.train(batch, 2, 2)
        assert all(th.equal(a, b) for a, b in zip(learner.critic.parameters(), learner.target_critic.parameters()))
    learner.save_models(str(tmp_path))
    restored = LearnMAA2CGTLearner(BasicMAC(batch.scheme, {"agents": 3}, args), batch.scheme, Logger(), args)
    restored.load_models(str(tmp_path))
    np.testing.assert_allclose(restored._tabular_policy(), learner._tabular_policy())
    assert restored.critic_training_steps == learner.critic_training_steps
    assert all(th.equal(a, b) for a, b in zip(restored.target_critic.parameters(), learner.target_critic.parameters()))
    if standardise_returns:
        th.testing.assert_close(restored.ret_ms.mean, learner.ret_ms.mean)
        th.testing.assert_close(restored.ret_ms.var, learner.ret_ms.var)
        assert restored.ret_ms.count == learner.ret_ms.count
    restored.train(batch, 2, 2)  # Phi is derived again from the loaded actor.


def test_zero_potential_training_matches_maa2c(monkeypatch):
    import copy
    args = arguments()
    batch = mixed_batch(args)
    mac = BasicMAC(batch.scheme, {"agents": 3}, args)
    baseline = ActorCriticLearner(mac, batch.scheme, Logger(), args)
    learner = LearnMAA2CGTLearner(copy.deepcopy(mac), batch.scheme, Logger(), args)
    learner.critic.load_state_dict(baseline.critic.state_dict())
    learner.target_critic.load_state_dict(baseline.target_critic.state_dict())
    update = learner._update_potentials

    def zero_potentials(device):
        update(device)
        learner.Phi.zero_()

    monkeypatch.setattr(learner, "_update_potentials", zero_potentials)
    baseline.train(batch, 1, 1)
    learner.train(batch, 1, 1)
    for first, second in zip(baseline.mac.parameters(), learner.mac.parameters()):
        th.testing.assert_close(first, second)
    for first, second in zip(baseline.critic.parameters(), learner.critic.parameters()):
        th.testing.assert_close(first, second)
    for first, second in zip(baseline.target_critic.parameters(), learner.target_critic.parameters()):
        th.testing.assert_close(first, second)


def test_first_update_diagnostics_are_optional_and_do_not_change_training(capsys):
    import copy
    args = arguments()
    batch = mixed_batch(args)
    plain = LearnMAA2CGTLearner(BasicMAC(batch.scheme, {"agents": 3}, args), batch.scheme, Logger(), args)
    verbose = copy.deepcopy(plain)
    verbose.args.gep_print_first_update = True
    empty = copy.deepcopy(batch)
    empty["filled"].zero_()
    verbose.train(empty, 0, 0)
    assert not verbose._printed_first_update
    capsys.readouterr()
    plain.train(batch, 1, 1)
    assert "first-update diagnostics" not in capsys.readouterr().out
    verbose.train(batch, 1, 1)
    output = capsys.readouterr().out
    assert output.count("first-update diagnostics") == 1
    assert "terminal=3" in output and "Agent 2:" in output
    for name in ("trace_A", "trace_B", "signal_threshold", "lambda_max", "x_last",
                 "relative_residual", "unshaped_quotient", "shaped_quotient",
                 "unshaped_regularized_quotient", "shaped_regularized_quotient", "status"):
        assert name in output
    for first, second in zip(plain.mac.parameters(), verbose.mac.parameters()):
        th.testing.assert_close(first, second)
    for first, second in zip(plain.critic.parameters(), verbose.critic.parameters()):
        th.testing.assert_close(first, second)
    verbose.train(batch, 2, 2)
    assert "first-update diagnostics" not in capsys.readouterr().out


class FixedMAC:
    def __init__(self, n_agents):
        self.n_agents = n_agents
        self.action_selector = NS()

    def init_hidden(self, batch_size):
        pass

    def select_actions(self, batch, t_ep, t_env, bs=slice(None), test_mode=False):
        count = batch.batch_size if isinstance(bs, slice) else len(bs)
        return th.arange(self.n_agents).expand(count, -1)


@pytest.mark.parametrize("runner_name", ["episode", "parallel"])
@pytest.mark.parametrize("boundary", ["terminal", "terminal_before_limit", "truncation", "legacy_limit"])
def test_runners_preserve_true_terminal(runner_name, boundary, monkeypatch):
    from runners.episode_runner import EpisodeRunner
    from runners.parallel_runner import ParallelRunner
    n = 3
    is_goal = boundary in {"terminal", "terminal_before_limit"}
    limit = 5 if boundary == "terminal_before_limit" else 3 if boundary == "terminal" else 2
    length = n if is_goal else limit
    if boundary == "legacy_limit":
        from envs import REGISTRY
        from envs.gymma import GymmaWrapper

        class LegacyGymma(GymmaWrapper):
            def step(self, actions):
                obs, reward, terminated, truncated, info = super().step(actions)
                return obs, reward, terminated or truncated, False, {**info, "episode_limit": truncated}

        monkeypatch.setitem(REGISTRY, "gymma", LegacyGymma)
    args = arguments(batch_size_run=1 if runner_name == "episode" else 2)
    args.env_args["time_limit"] = limit
    runner = (EpisodeRunner if runner_name == "episode" else ParallelRunner)(args, Logger())
    scheme = replay_scheme(n)
    runner.setup(scheme, {"agents": n}, {"actions": ("actions_onehot", [OneHot(out_dim=n)])}, FixedMAC(n))
    try:
        batch = runner.run()
        assert batch["terminated"][:, length - 1, 0].bool().tolist() == [is_goal] * args.batch_size_run
        assert transition_mask(batch).sum().item() == length * args.batch_size_run
        model = StageGateMMDPDynamicsAdapter(args)
        assert model.states_to_indices(batch["state"][:, length]).tolist() == [length] * args.batch_size_run
    finally:
        runner.close_env()
        if runner_name == "parallel":
            for process in runner.ps:
                process.join(timeout=5)


@pytest.mark.skipif(not th.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_training():
    args = arguments(use_cuda=True)
    batch = mixed_batch(args)
    learner = LearnMAA2CGTLearner(BasicMAC(batch.scheme, {"agents": 3}, args), batch.scheme, Logger(), args)
    learner.cuda()
    batch.to("cuda")
    learner.train(batch, 1, 1)
    assert learner.Phi.is_cuda
    assert th.isfinite(learner.Phi).all()
