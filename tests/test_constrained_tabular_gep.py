"""Independent alignment, optimality and PBRS boundary checks."""
from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from learners.learnmaa2c_gt_learner import LearnMAA2CGTLearner, transition_mask
from utils.constrained_tabular_gep import AlignedPotentialSolver
from utils.dynamics_adapters.base import TabularDynamicsAdapter


class OneStateModel(TabularDynamicsAdapter):
    """Collect, wait, or take a zero-reward action with half continuation."""
    def get_num_states(self):
        return 2

    def get_terminal_state(self):
        return 1

    def get_non_terminal_states(self):
        return [0]

    def get_active_agents_per_state(self):
        return {0: [0]}

    def get_initial_state_distribution(self):
        return np.ones((1, 1))

    def get_policy_inputs(self):
        return dict(state=np.arange(2)[:, None], obs=np.zeros((2, 1, 1)),
                    avail_actions=np.ones((2, 1, 3)))

    def get_transition_probabilities(self, states, actions):
        cont = np.array([0., 1., 0.5])[actions[:, 0]]
        return np.column_stack((cont, 1-cont))


def fixture_solver(monkeypatch, direction, gamma=0.8, margin=0.5):
    model = OneStateModel(SimpleNamespace(n_agents=1, n_actions=3))
    oracle = SimpleNamespace(evaluate=lambda states, actions: actions[:, 0] == 0)
    solver = AlignedPotentialSolver(model, oracle, gamma, margin=margin)
    policy = np.ones((1, 1, 3))
    matrices = solver.compute_matrices(policy)
    vector = [direction, 1.]
    # Q(p) = (direction*p + 1)^2 / (1+p^2); the unconstrained maximum is p=direction.
    matrices = replace(matrices, numerator=np.outer(vector, vector)[None],
                       denominator=(np.eye(2)*(1-solver.gep_eps))[None])
    monkeypatch.setattr(solver, "compute_matrices", lambda policy: matrices)
    return solver, policy


@pytest.mark.parametrize("direction, expected, branch", [(0.3, 0.3, "direct"), (1., 0.625, "constrained")])
def test_analytical_optimum_and_free_tie(monkeypatch, direction, expected, branch):
    solver, policy = fixture_solver(monkeypatch, direction)
    result = solver.solve(policy)
    diag = result.diagnostics[0]
    p = result.phi[0, 0]
    assert p == pytest.approx(expected, abs=1e-7)
    assert result.phi[0, 1] == 0
    assert diag["ordered_pairs"] == 2
    assert diag["status"] == branch and diag["certified"]
    exact = (direction*expected+1)**2 / (expected**2+1)
    assert diag["shaped_regularized_quotient"] == pytest.approx(exact)
    assert diag["upper_bound"] >= exact - 1e-13
    assert diag["optimality_gap"] < 1e-6
    shaped = (solver.r_mmdp[:, 0] + solver.L[:, 0]*p).astype(np.float32)
    assert np.min(shaped[0]-shaped[1:]) >= solver.margin-solver.feasibility_tol
    assert shaped[1] != shaped[2]


def test_rounding_rejects_model_feasible_top(monkeypatch):
    gamma = 1e-5
    direction = (1-4e-4)/gamma
    solver, policy = fixture_solver(monkeypatch, direction, gamma=gamma, margin=1e-4)
    rows = solver.r_mmdp[:, 0] + solver.L[:, 0]*direction
    assert rows[0]-rows[1] > solver.margin
    assert np.float32(rows[0]) == np.float32(rows[1])
    diag = solver.solve(policy).diagnostics[0]
    assert diag["status"] == "constrained"
    assert diag["min_shaped_gap"] >= solver.margin-solver.feasibility_tol


def test_suboptimal_feasible_candidate_is_uncertified(monkeypatch):
    solver, policy = fixture_solver(monkeypatch, 1)
    monkeypatch.setattr(solver, "_optimize", lambda *args: np.zeros(1))
    diag = solver.solve(policy).diagnostics[0]
    assert diag["status"] == "constrained" and diag["reason"] == "uncertified"
    assert diag["optimality_gap"] > 0.8


def test_micro_lbf_all_gaps_and_trajectory_residuals():
    pytest.importorskip("lbforaging")
    from envs.micro_lbf import MicroLBF
    from utils.dynamics_adapters.micro_lbf import MicroLBFAdapter
    from utils.reward_oracles.micro_lbf import MicroLBFRewardOracle

    args = SimpleNamespace(n_agents=2, n_actions=6, reward_scalarisation="sum", tabular_max_rows=8192,
                           env_args=dict(key="Foraging-micro-4x4-2p-1f-coop-v3", time_limit=50))
    model = MicroLBFAdapter(args)
    solver = AlignedPotentialSolver(model, MicroLBFRewardOracle(args), 0.99)
    assert len(solver.nonterminal) == 210 and len(solver.rows.joint_actions) == 7560
    # Use each simulator successor and the replay reward path, independently
    # of the optimizer's deduplicated inequalities.
    rows = solver.rows
    following = model.successors[rows.state_indices, rows.joint_actions @ [6, 1]]
    raw = (following == model.get_terminal_state()).astype(np.float32)
    np.testing.assert_array_equal(raw, solver.r_mmdp[:, 0])
    states = model.get_policy_inputs()["state"]
    all_rows = dict(state=torch.tensor(np.stack([states[rows.state_indices], states[following]], axis=1)),
                    actions=torch.tensor(np.tile(rows.joint_actions[:, None, :, None], (1, 2, 1, 1))),
                    filled=torch.ones((7560, 2, 1)), terminated=torch.zeros((7560, 2, 1)),
                    reward=torch.tensor(np.repeat(raw[:, None, None], 2, axis=1)))

    # Find a legal collecting path from reset, then execute in the real env.
    terminal = model.get_terminal_state()
    paths = {0: []}
    queue = deque([0])
    while terminal not in paths:
        s = queue.popleft()
        for action, successor in enumerate(model.successors[s]):
            if successor not in paths:
                paths[successor] = paths[s] + [divmod(action, 6)]
                queue.append(successor)
    trajectories = []
    env = MicroLBF()
    try:
        for sequence in (paths[terminal], [(0, 0)]*50):
            obs, _ = env.reset()
            visited, rewards = [np.concatenate(obs)], []
            for joint in sequence:
                obs, reward, collected, cutoff, _ = env.step(joint)
                visited.append(np.concatenate(obs))
                rewards.append(sum(reward))
            assert collected == (sequence == paths[terminal]) and collected != cutoff
            length = len(sequence)
            batch = dict(state=torch.tensor(np.array(visited))[None],
                         actions=torch.tensor(sequence + [(0, 0)])[None, :, :, None],
                         reward=torch.tensor(rewards + [0], dtype=torch.float32)[None, :, None],
                         terminated=torch.zeros((1, length+1, 1)), filled=torch.ones((1, length+1, 1)))
            batch["terminated"][0, length-1] = collected
            trajectories.append((batch, collected))
    finally:
        env.close()

    learner = SimpleNamespace(adapter=model, potential_solver=solver, n_agents=2)
    maxima = {True: 0., False: 0.}
    worst_gap_error = 0.
    last_phi = None
    for policy in (np.ones_like(solver.availability), np.exp(np.random.default_rng(7).normal(
            scale=0.1, size=solver.availability.shape))):
        fit = solver.solve(policy)
        assert last_phi is None or not np.allclose(last_phi, fit.phi)
        last_phi = fit.phi
        learner.Phi = torch.tensor(fit.phi)
        applied = LearnMAA2CGTLearner._shaped_rewards(learner, all_rows, transition_mask(all_rows))
        for i, pairs in enumerate(solver.pairs):
            assert len(pairs.high) == 60
            # Enumerate the strict pairs independently in state/joint-action order.
            collect, fail = [], []
            for block in rows.slices.values():
                other = rows.joint_actions[block, 1-i]
                h, l = np.where((raw[block, None] > raw[block]) & (other[:, None] == other))
                collect.extend(block.start+h)
                fail.extend(block.start+l)
            assert set(zip(collect, fail)) == set(zip(pairs.high, pairs.low))
            expected = 1-solver.gamma*fit.phi[i, following[fail]]
            measured = (applied[collect, 0, i].double()-applied[fail, 0, i].double()).numpy()
            worst_gap_error = max(worst_gap_error, np.max(np.abs(expected-measured)))
            assert expected.min() >= solver.margin and measured.min() >= solver.margin-solver.feasibility_tol
            assert measured.min() == pytest.approx(fit.diagnostics[i]["min_shaped_gap"], abs=1e-9)
        for batch, collected in trajectories:
            shaped = LearnMAA2CGTLearner._shaped_rewards(learner, batch, transition_mask(batch))
            discounts = solver.gamma ** np.arange(shaped.shape[1])
            total = discounts @ (shaped[0].double()-batch["reward"][0, :-1].double()).numpy()
            ends = model.states_to_indices(batch["state"][0, [0, -1]])
            expected = -fit.phi[:, ends[0]] + solver.gamma**len(discounts)*fit.phi[:, ends[1]]
            maxima[collected] = max(maxima[collected], max(abs(total-expected)))
    print(f"Two fitted tables: collection residual {maxima[True]:.9g}, timeout residual "
          f"{maxima[False]:.9g}, max collect-versus-fail gap error {worst_gap_error:.9g}")
    assert worst_gap_error < 2e-6 and max(maxima.values()) < 2e-6


def test_two_sided_bound_for_two_active_faces():
    from utils.constrained_tabular_gep import global_upper_bound

    # Q=(1+p+q)^2/(1+p^2+q^2), -1 <= p,q <= 1/2. The two upper
    # constraints are both active at (1/2,1/2); neither face alone certifies it.
    slopes = np.vstack([np.eye(2), -np.eye(2)])
    margin = 0.1
    pairs = SimpleNamespace(slopes=slopes, offsets=margin+np.array([1., 1., .5, .5]))
    exact = 8/3
    upper = global_upper_bound(np.ones((3, 3)), np.eye(3), pairs, margin, 3., True, exact)
    assert exact - 1e-13 <= upper <= exact + 1e-6
