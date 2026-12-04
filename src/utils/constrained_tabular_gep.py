"""One-step team preference constraints on the affine tabular GEP."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.linalg import eigh, eigvalsh, null_space
from scipy.optimize import LinearConstraint, linprog, minimize, nnls

from utils.learnability_pbrs import LearnabilityPotentialSolver


@dataclass
class OrderedPairs:
    high: np.ndarray
    low: np.ndarray
    # Unique model inequalities in the form slopes @ phi + offsets >= margin.
    slopes: np.ndarray
    offsets: np.ndarray
    rows: np.ndarray
    high_local: np.ndarray
    low_local: np.ndarray

    @classmethod
    def from_model(cls, solver, agent):
        high, low = [], []
        rewards = solver.r_mmdp[:, 0]
        for pos, state in enumerate(solver.nonterminal):
            block = solver.rows.slices[state]
            active = solver.rows.active_agents[state]
            if agent not in active:
                continue
            actions = solver.rows.actions[state]
            legal = solver.availability[pos, list(active), actions].all(axis=1)
            valid = np.flatnonzero(legal)
            others = np.delete(actions[valid], active.index(agent), axis=1)
            for fixed in np.unique(others, axis=0):
                rows = valid[np.all(others == fixed, axis=1)] + block.start
                better, worse = np.where(rewards[rows, None] > rewards[rows])
                high.extend(rows[better])
                low.extend(rows[worse])
        h, l = np.asarray(high, dtype=int), np.asarray(low, dtype=int)
        coeff = np.unique(np.column_stack((solver.gamma * (solver.P[h] - solver.P[l]),
                                           rewards[h] - rewards[l])), axis=0)
        rows, inverse = np.unique(np.r_[h, l], return_inverse=True)
        return cls(h, l, coeff[:, :-1], coeff[:, -1], rows, inverse[:len(h)], inverse[len(h):])


def spectral_allowance(A, B, value, b_min):
    # Backward error allowance for symmetric definite eigenproblems, in
    # quotient units. Orthonormal face projections preserve the B lower bound.
    eps = np.finfo(float).eps
    return 64 * len(A) * eps * (np.linalg.norm(A, np.inf)
                                + abs(value) * np.linalg.norm(B, np.inf)) / b_min


def global_upper_bound(A, B, pairs, margin, leading, violates_model, achieved):
    """Bound the homogeneous relaxation, including the affine limit t=0."""
    size = len(A)
    b_min = eigvalsh(B, subset_by_index=[0, 0])[0]
    if not np.isfinite(b_min) or b_min <= 0:
        return np.inf
    if not np.isfinite(leading):
        leading = eigvalsh(A, B, subset_by_index=[size-1, size-1])[0]
    pad = spectral_allowance(A, B, leading, b_min)
    upper = leading + pad
    if not violates_model:
        return upper
    second = eigvalsh(A, B, subset_by_index=[size-2, size-2])[0]
    if leading - second <= 2*pad:
        return upper

    # A finite interior maximum has to be a leading eigendirection.
    # The other candidates are on an alignment face or at infinity.
    faces = np.column_stack((pairs.slopes, pairs.offsets - margin))
    infinity = np.zeros(size)
    infinity[-1] = 1.
    faces = np.vstack((faces, infinity))

    def face_bound(normal):
        basis = null_space(normal.reshape(1, -1))
        return eigvalsh(basis.T @ A @ basis, basis.T @ B @ basis,
                        subset_by_index=[size-2, size-2])[0] + pad

    face_upper = max(face_bound(normal) for normal in faces if np.any(normal))
    upper = min(upper, face_upper)

    # Above the second eigenvalue the superlevel set consists of two convex
    # cones (one per sign of the leading eigencoordinate). For either cone,
    # a nonnegative combination of the inequalities that excludes its pole
    # bounds the entire feasible part by the GEP on that separating plane:
    # a segment from a feasible point to the pole must cross the plane.
    # Fit candidate planes in eigen-coordinates; verify their bounds directly.
    target = achieved + 0.5e-6 * max(1., abs(achieved))
    if not second + pad < target < leading - pad:
        return upper
    values, vectors = eigh(A, B)
    coordinates = faces @ vectors
    weights = np.sqrt((leading - target) / (target - values[:-1]))
    weighted = coordinates.copy()
    weighted[:, :-1] *= weights
    side_bounds = []
    for sign in (-1, 1):
        goal = np.zeros(size)
        goal[-1] = -sign
        try:
            multipliers, _ = nnls(weighted.T, goal)
        except (RuntimeError, np.linalg.LinAlgError):
            return upper
        normal = multipliers @ faces
        projection = normal @ vectors[:, -1]
        if sign*projection >= -1e-10*np.linalg.norm(normal)*np.linalg.norm(vectors[:, -1]):
            return upper
        side_bounds.append(face_bound(normal))
    return min(upper, max(second + pad, *side_bounds))


class AlignedPotentialSolver(LearnabilityPotentialSolver):
    """Run the baseline GEP first and optimize each failing agent separately."""

    def __init__(self, *args, margin=1e-4, feasibility_tol=1e-7, reward_dtype=np.float32, **kwargs):
        super().__init__(*args, **kwargs)
        if not (np.isfinite(margin) and 0 < feasibility_tol < margin):
            raise ValueError("Alignment requires a finite margin > feasibility tolerance > 0.")
        self.margin = margin
        self.feasibility_tol = feasibility_tol
        self.reward_dtype = np.dtype(reward_dtype)
        self.pairs = [OrderedPairs.from_model(self, i) for i in range(self.adapter.n_agents)]
        self.previous = None

    def solve(self, policy):
        start = perf_counter()
        solution = super().solve(policy)
        gep_seconds = perf_counter() - start
        for i, pairs in enumerate(self.pairs):
            tic = perf_counter()
            A = solution.matrices.numerator[i]
            raw_B = solution.matrices.denominator[i]
            B = raw_B + self.gep_eps * np.eye(len(A))
            diag = solution.diagnostics[i]
            original = solution.phi[i, self.nonterminal]
            rows = pairs.rows
            operator = self.L[rows]
            reward = self.r_mmdp[rows, 0].astype(self.reward_dtype)

            def gaps(phi):
                shaped = (reward + operator @ phi).astype(self.reward_dtype).astype(float)
                return shaped[pairs.high_local] - shaped[pairs.low_local]

            def feasible(phi):
                return (np.isfinite(phi).all()
                        and np.all(pairs.slopes @ phi + pairs.offsets >= self.margin)
                        and np.all(gaps(phi) >= self.margin - self.feasibility_tol))

            direct = not solution.fallback[i] and feasible(original)
            violation = self.margin - (pairs.slopes @ original + pairs.offsets)
            # Use face tightening only for a resolved violation by a valid
            # leading vector. A rounding-only rejection does not suffice.
            violates_model = not solution.fallback[i] and np.any(violation > self.feasibility_tol)
            phi = original
            if not direct:
                phi = self._optimize(i, A, B, pairs, original, feasible, gaps)
            solution.phi[i, self.nonterminal] = phi
            x = np.r_[phi, 1.]
            value = self._quotient(x, A, B)
            try:
                upper = global_upper_bound(A, B, pairs, self.margin, diag["lambda_max"],
                                           violates_model, value)
            except np.linalg.LinAlgError:
                # Bound construction is independent of the feasible candidate.
                # Retry just the unrestricted spectral bound.
                try:
                    upper = global_upper_bound(A, B, pairs, self.margin, diag["lambda_max"],
                                               False, value)
                except np.linalg.LinAlgError:
                    upper = np.inf
            if upper < value:  # An inconsistent numerical bound cannot certify anything.
                upper = np.inf
            if not feasible(phi):
                raise ValueError(f"Agent {i}: final table failed the independent reward check.")
            gap = upper - value
            certified = np.isfinite(upper) and gap <= 1e-6 * max(1., abs(upper))
            diag.update(unconstrained_status=diag["status"], status="direct" if direct else "constrained",
                        reason="certified" if certified else "uncertified",
                        constrained=int(not direct), certified=int(certified), ordered_pairs=len(pairs.high),
                        min_shaped_gap=float(np.min(gaps(phi), initial=np.inf)),
                        upper_bound=upper, optimality_gap=gap, shared_gep_seconds=gep_seconds,
                        alignment_seconds=perf_counter()-tic,
                        shaped_quotient=self._quotient(x, A, raw_B), shaped_regularized_quotient=value,
                        max_abs_Phi=float(np.max(np.abs(phi))))
        self.previous = solution.phi.copy()
        return solution

    def _optimize(self, agent, A, B, pairs, original, feasible, gaps):
        slopes, offsets = pairs.slopes, pairs.offsets
        start = np.zeros(len(A)-1)
        if not feasible(start):
            init = linprog(np.zeros_like(start), A_ub=-slopes, b_ub=offsets-self.margin,
                           bounds=(None, None), method="highs")
            if not init.success:
                worst = int(np.argmin(gaps(start)))
                raise ValueError(f"Agent {agent}: alignment feasibility solve failed: {init.message}; "
                                 f"worst zero-table pair rows {pairs.high[worst]}, {pairs.low[worst]}.")
            start = init.x
        direction = original - start
        change = slopes @ direction
        falling = change < 0
        fraction = np.min((slopes @ start + offsets - self.margin)[falling] / -change[falling],
                          initial=1.)
        starts = [start, start + np.clip(fraction, 0, 1)*direction]
        if self.previous is not None:
            previous = self.previous[agent, self.nonterminal]
            if feasible(previous):
                starts.append(previous)

        def objective(phi):
            x = np.r_[phi, 1.]
            ax, bx = A @ x, B @ x
            denominator = x @ bx
            value = (x @ ax) / denominator
            return -value, -2*(ax[:-1] - value*bx[:-1]) / denominator

        best = None
        best_value = -np.inf

        def consider(phi):
            nonlocal best, best_value
            if feasible(phi):
                score = self._quotient(np.r_[phi, 1.], A, B)
                if score > best_value:
                    best, best_value = phi.copy(), score

        constraints = [LinearConstraint(slopes, self.margin-offsets, np.inf)] if len(slopes) else []
        for seed in np.unique(starts, axis=0):
            consider(seed)
            result = minimize(objective, seed, method="SLSQP", jac=True, constraints=constraints,
                              callback=consider, options=dict(ftol=1e-10, maxiter=300))
            consider(result.x)
            # Roundoff near an active face can put the final iterate just outside.
            # Interpolate toward a strict interior point for verification only.
            for weight in (1e-12, 1e-9, 1e-6):
                consider((1-weight)*result.x + weight*start)
        if best is None:
            worst = int(np.argmin(gaps(start)))
            raise ValueError(f"Agent {agent}: no verified feasible potential; "
                             f"worst start pair rows {pairs.high[worst]}, {pairs.low[worst]}.")
        return best
