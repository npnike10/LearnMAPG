"""Analytical LearnMAA2C-GT solver; see LEARNMAA2C_GT_SPEC.md sections 2–7."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from utils.tabular_evaluation import discounted_state_occupancy


@dataclass(frozen=True)
class LearnabilityMatrices:
    state_transition: np.ndarray
    state_occupancy: np.ndarray
    action_occupancy: np.ndarray
    effective_policy: np.ndarray
    numerator: np.ndarray
    denominator: np.ndarray
    signal_scale: np.ndarray


@dataclass(frozen=True)
class PotentialSolution:
    phi: np.ndarray
    eigenvalues: np.ndarray
    fallback: np.ndarray
    matrices: LearnabilityMatrices
    diagnostics: tuple[dict, ...]


class LearnabilityPotentialSolver:
    """Cache environment operators; solve an independent real GEP per agent.

    All analytical work uses CPU float64. Policies are detached by the caller.
    Variance blocks are contracted independently, exactly equivalent to forming
    the specified global block-diagonal M matrices without their K² storage.
    """

    def __init__(self, adapter, reward_oracle, gamma, gep_eps=1e-6, gep_scale_tol=1e-8,
                 gep_signal_tol=1e-10):
        if not np.isfinite(gamma) or not 0 <= gamma < 1:
            raise ValueError("LearnMAA2C-GT requires 0 <= gamma < 1.")
        if not np.isfinite(gep_eps) or gep_eps <= 0:
            raise ValueError("gep_eps must be finite and positive.")
        if not np.isfinite(gep_scale_tol) or gep_scale_tol <= 0:
            raise ValueError("gep_scale_tol must be finite and positive.")
        if not np.isfinite(gep_signal_tol) or gep_signal_tol < 0:
            raise ValueError("gep_signal_tol must be finite and nonnegative.")
        self.adapter = adapter
        self.gamma = float(gamma)
        self.gep_eps = float(gep_eps)
        self.gep_scale_tol = float(gep_scale_tol)
        self.gep_signal_tol = float(gep_signal_tol)
        self.rows = adapter.get_effective_action_rows()
        self.nonterminal = adapter.get_non_terminal_states()
        self.rho = np.asarray(adapter.get_initial_state_distribution(), dtype=np.float64)
        self.P, self.E, self.r_mmdp = adapter.get_effective_transitions_and_rewards(reward_oracle)
        self.L = self.gamma * self.P - self.E
        self.L_tilde = np.concatenate((self.L, self.r_mmdp), axis=1)
        self.availability = np.asarray(adapter.get_policy_inputs()["avail_actions"])[self.nonterminal]

    def normalize_policy(self, policy):
        policy = np.asarray(policy, dtype=np.float64)
        expected = (len(self.nonterminal), self.adapter.n_agents, self.adapter.n_actions)
        if policy.shape != expected or not np.isfinite(policy).all() or np.any(policy < 0):
            raise ValueError(f"Policy must be finite, nonnegative, and have shape {expected}.")
        masked = policy * self.availability
        mass = masked.sum(axis=-1, keepdims=True)
        if np.any(mass <= 0):
            raise ValueError("Policy has no probability mass on available actions.")
        return masked / mass

    def effective_probabilities(self, policy):
        probabilities = np.ones(len(self.rows.state_indices), dtype=np.float64)
        for position, state in enumerate(self.nonterminal):
            block = self.rows.slices[state]
            for column, agent in enumerate(self.rows.active_agents[state]):
                probabilities[block] *= policy[position, agent, self.rows.actions[state][:, column]]
        return probabilities

    def variance_blocks(self, position, agent, policy, effective_policy, occupancy,
                        uncancelled=False):
        """Return variance blocks, or their uncancelled numerical reference.

        The reference uses diag(p) + pp^T instead of covariance subtraction;
        it is used only to estimate roundoff, never to change the GEP matrices.
        """
        state = self.nonterminal[position]
        active = self.rows.active_agents[state]
        actions = self.rows.actions[state]
        p = effective_policy[self.rows.slices[state]]
        weight = float(occupancy[position, 0])
        if uncancelled:
            weight = abs(weight)
        covariance = lambda probs: np.diag(probs) + (1 if uncancelled else -1) * np.outer(probs, probs)
        signal = np.zeros((len(p), len(p)), dtype=np.float64)
        noise = np.zeros_like(signal)
        if agent not in active:  # A: varying the focal action cannot change the row.
            noise = 2.0 * weight * covariance(p)
        elif len(active) == 1:  # B: only the focal agent can change the row.
            signal = 2.0 * weight * covariance(p)
        else:  # C: exact conditional covariances over the active Cartesian product.
            focal_column = active.index(agent)
            other_columns = [column for column in range(len(active)) if column != focal_column]
            other_actions = actions[:, other_columns]
            for fixed_other in np.unique(other_actions, axis=0):
                indices = np.flatnonzero(np.all(other_actions == fixed_other, axis=1))
                other_probability = np.prod([
                    policy[position, active[column], action]
                    for column, action in zip(other_columns, fixed_other)
                ])
                focal_probs = policy[position, agent, actions[indices, focal_column]]
                signal[np.ix_(indices, indices)] += (
                    2.0 * weight * other_probability * covariance(focal_probs)
                )
            for focal_action in range(self.adapter.n_actions):
                indices = np.flatnonzero(actions[:, focal_column] == focal_action)
                other_probs = np.ones(len(indices), dtype=np.float64)
                for column in other_columns:
                    other_probs *= policy[position, active[column], actions[indices, column]]
                noise[np.ix_(indices, indices)] += (
                    2.0 * weight * policy[position, agent, focal_action] * covariance(other_probs)
                )
        return signal, noise

    def compute_matrices(self, policy):
        """Sections 2–5: occupancy and unregularized per-agent GEP matrices."""
        policy = self.normalize_policy(policy)
        effective = self.effective_probabilities(policy)
        size = len(self.nonterminal)
        transition = np.empty((size, size), dtype=np.float64)
        for position, state in enumerate(self.nonterminal):
            block = self.rows.slices[state]
            transition[position] = effective[block] @ self.P[block]
        occupancy = discounted_state_occupancy(transition, self.rho, self.gamma)
        if not np.isfinite(occupancy).all() or np.any(occupancy < -1e-12):
            raise ValueError("Invalid analytical occupancy; check tabular transition dynamics.")
        action_occupancy = occupancy[self.rows.state_positions, 0, None] * effective[:, None]
        numerator = np.zeros((self.adapter.n_agents, size + 1, size + 1), dtype=np.float64)
        denominator = np.zeros_like(numerator)
        signal_scale = np.zeros(self.adapter.n_agents, dtype=np.float64)
        for agent in range(self.adapter.n_agents):
            for position, state in enumerate(self.nonterminal):
                signal, noise = self.variance_blocks(position, agent, policy, effective, occupancy)
                operator = self.L_tilde[self.rows.slices[state]]
                numerator[agent] += operator.T @ signal @ operator
                denominator[agent] += operator.T @ noise @ operator
                reference, _ = self.variance_blocks(
                    position, agent, policy, effective, occupancy, uncancelled=True
                )
                absolute_operator = np.abs(operator)
                signal_scale[agent] += np.trace(
                    absolute_operator.T @ reference @ absolute_operator
                )
        numerator = 0.5 * (numerator + numerator.transpose(0, 2, 1))
        denominator = 0.5 * (denominator + denominator.transpose(0, 2, 1))
        return LearnabilityMatrices(transition, occupancy, action_occupancy, effective,
                                    numerator, denominator, signal_scale)

    @staticmethod
    def _quotient(vector, numerator, denominator):
        # Homogeneous normalization avoids squaring very large scaled potentials.
        vector = vector / np.max(np.abs(vector))
        signal = float(vector @ numerator @ vector)
        noise = float(vector @ denominator @ vector)
        if noise == 0:
            return float("nan") if signal == 0 else float(np.copysign(np.inf, signal))
        return signal / noise

    def solve(self, policy):
        """Sections 6–7: largest eigenvector, affine scaling, terminal-zero reconstruction."""
        matrices = self.compute_matrices(policy)
        phi = np.zeros((self.adapter.n_agents, self.adapter.get_num_states()), dtype=np.float64)
        eigenvalues = np.full(self.adapter.n_agents, np.nan, dtype=np.float64)
        fallback = np.zeros(self.adapter.n_agents, dtype=bool)
        identity = np.eye(len(self.nonterminal) + 1)
        dimension = max(1, len(self.rows.state_indices), len(identity))
        roundoff_factor = 64 * np.finfo(np.float64).eps * dimension
        diagnostics = []
        for agent in range(self.adapter.n_agents):
            numerator = matrices.numerator[agent]
            denominator = matrices.denominator[agent]
            regularized = denominator + self.gep_eps * identity
            threshold = max(self.gep_signal_tol, roundoff_factor * matrices.signal_scale[agent])
            diagnostic = {
                "trace_A": float(np.trace(numerator)),
                "trace_B": float(np.trace(denominator)),
                "signal_scale": float(matrices.signal_scale[agent]),
                "signal_threshold": threshold,
                "lambda_max": float("nan"),
                "x_last": float("nan"),
                "direction_signal": float("nan"),
                "relative_residual": float("nan"),
                "status": "accepted",
            }
            scale_val = float("nan")
            reason = None
            try:
                if diagnostic["trace_A"] <= threshold:
                    diagnostic["status"] = "zero_signal"
                    reason = f"trace(A)={diagnostic['trace_A']:.3e} <= signal threshold {threshold:.3e}"
                else:
                    values, vectors = eigh(numerator, regularized)
                    eigenvector = vectors[:, -1]
                    scale_val = float(eigenvector[-1])
                    diagnostic["x_last"] = scale_val
                    diagnostic["lambda_max"] = float(values[-1])
                    if not np.isfinite(values).all() or not np.isfinite(eigenvector).all():
                        diagnostic["status"] = "nonfinite_eigenpair"
                        reason = "GEP produced nonfinite eigenvalues or eigenvector"
                    else:
                        unit = eigenvector / np.max(np.abs(eigenvector))
                        unit /= np.linalg.norm(unit)
                        diagnostic["direction_signal"] = float(unit @ numerator @ unit)
                        residual = np.linalg.norm(numerator @ unit - values[-1] * (regularized @ unit))
                        residual_scale = np.linalg.norm(numerator) + abs(values[-1]) * np.linalg.norm(regularized)
                        diagnostic["relative_residual"] = float(residual / residual_scale) if residual_scale else float(residual)
                        if diagnostic["direction_signal"] <= threshold:
                            diagnostic["status"] = "unresolved_direction_signal"
                            reason = f"selected-direction signal <= signal threshold {threshold:.3e}"
                        elif abs(scale_val) < self.gep_scale_tol:
                            diagnostic["status"] = "affine_scale_failure"
                            reason = (f"GEP eigenvector last element x[-1]={scale_val:.3e} "
                                      f"is close to zero (< {self.gep_scale_tol})")
                        else:
                            scaled = eigenvector / scale_val
                            if not np.isfinite(scaled).all():
                                diagnostic["status"] = "affine_scale_failure"
                                reason = "scaled GEP eigenvector is nonfinite"
                            else:
                                phi[agent, self.nonterminal] = scaled[:-1]
                                eigenvalues[agent] = values[-1]
            except (np.linalg.LinAlgError, ValueError) as exc:
                diagnostic["status"] = "solver_failure"
                reason = f"GEP solve failed ({exc}); x[-1]={scale_val:.3e}"
            if reason is not None:
                fallback[agent] = True
                print(f"[LearnMAA2C-GT WARNING] Agent {agent}: {reason}. "
                      f"Falling back to zero potential Phi_{agent} = 0 for this update.", flush=True)
            phi[agent, self.adapter.get_terminal_state()] = 0.0
            baseline = np.zeros(len(identity))
            baseline[-1] = 1.0
            applied = np.append(phi[agent, self.nonterminal], 1.0)
            diagnostic.update({
                "reason": reason or "accepted",
                "unshaped_quotient": self._quotient(baseline, numerator, denominator),
                "shaped_quotient": self._quotient(applied, numerator, denominator),
                "unshaped_regularized_quotient": self._quotient(baseline, numerator, regularized),
                "shaped_regularized_quotient": self._quotient(applied, numerator, regularized),
                "max_abs_Phi": float(np.max(np.abs(phi[agent]))),
            })
            diagnostics.append(diagnostic)
        return PotentialSolution(phi, eigenvalues, fallback, matrices, tuple(diagnostics))

    def format_diagnostics(self, solution):
        """Describe the applied potentials separately from the raw eigenpairs."""
        lines = ["[LearnMAA2C-GT first-update diagnostics]",
                 "Phi rows=agent IDs; columns=state IDs "
                 f"{list(range(self.adapter.get_num_states()))}; terminal={self.adapter.get_terminal_state()}",
                 np.array2string(solution.phi, precision=8, threshold=np.inf),
                 "Quotients use raw B unless explicitly labeled regularized (B + eps I).",
                 "nan means unavailable or undefined (0/0); inf means a nonzero signal / zero noise."]
        for agent, diagnostic in enumerate(solution.diagnostics):
            lines.append(f"Agent {agent}: " + ", ".join(
                f"{name}={value:.8e}" if isinstance(value, (float, np.floating)) else f"{name}={value}"
                for name, value in diagnostic.items()
            ))
        return "\n".join(lines)
