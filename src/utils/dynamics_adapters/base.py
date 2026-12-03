"""Transient tabular model interface (algorithm specification sections 0–1)."""

from dataclasses import dataclass
from itertools import product
from math import prod
from typing import Any

import numpy as np
import torch as th


@dataclass(frozen=True)
class EffectiveActionRows:
    """State-major rows; active-agent actions use lexicographic ordering."""

    state_indices: np.ndarray
    state_positions: np.ndarray
    joint_actions: np.ndarray
    active_agents: dict[int, tuple[int, ...]]
    actions: dict[int, np.ndarray]
    slices: dict[int, slice]


class TabularDynamicsAdapter:
    """Known finite MMDP with one terminal state and state-based policy inputs.

    Model hooks return arrays indexed by *full* state IDs. Transient columns
    follow get_non_terminal_states(), which need not be numerically sorted.
    Inactive actions must affect neither transitions nor oracle rewards.
    """

    def __init__(self, args):
        self.n_agents = int(args.n_agents)
        self.n_actions = int(args.n_actions)
        self.max_rows = int(getattr(args, "tabular_max_rows", 4096))
        if min(self.n_agents, self.n_actions, self.max_rows) < 1:
            raise ValueError("Agent/action counts and tabular_max_rows must be positive.")
        self._rows = None
        self._row_lookup = {}

    def get_num_states(self) -> int:
        raise NotImplementedError

    def get_non_terminal_states(self) -> list[int]:
        raise NotImplementedError

    def get_terminal_state(self) -> int:
        raise NotImplementedError

    def get_initial_state_distribution(self) -> np.ndarray:
        """Return rho_0, shape (S_nt, 1), in non-terminal column order."""
        raise NotImplementedError

    def get_active_agents_per_state(self) -> dict[int, list[int]]:
        raise NotImplementedError

    def get_policy_inputs(self) -> dict[str, np.ndarray]:
        """Return full-state tables: state [S,D], obs [S,N,O], avail_actions [S,N,A].

        These must match replay encodings, including any observation padding.
        Action slots unavailable to a particular agent have a zero mask.
        """
        raise NotImplementedError

    def get_transition_probabilities(
        self, state_indices: np.ndarray, joint_actions: np.ndarray
    ) -> np.ndarray:
        """Return full next-state probabilities [K,S] without stepping an env."""
        raise NotImplementedError

    def states_to_indices(self, state_batch: th.Tensor) -> th.Tensor:
        """Decode valid full-state observations, preserving batch dimensions."""
        raise NotImplementedError

    def get_diagnostic_spec(self):
        """Opt in with objective, collection_horizon, reward_mode and boundary semantics.

        objective must be 'discounted'; episode limits are collection cutoffs.
        boundary must be 'terminal_or_limit'; observations
        and action masks must be exactly the state tables used in training.
        reward_mode: 'deterministic' R(s,a), or 'stochastic' with sample_rewards.
        Return None when this distribution/encoding contract is not available.
        """
        return None

    def sample_rewards(self, states, joint_actions, next_states, rng, reward_oracle):
        """Sample raw scalar team rewards conditional on (s,a,s'), using only rng.

        Required for stochastic reward_mode. Its expectation under the supplied
        transitions must match reward_oracle.evaluate(s,a), including scalarization.
        """
        raise NotImplementedError("Stochastic rewards require a matching diagnostic sampler.")

    def validate(self):
        num_states = self.get_num_states()
        terminal = self.get_terminal_state()
        nonterminal = self.get_non_terminal_states()
        if num_states < 2 or terminal not in range(num_states):
            raise ValueError("A tabular model needs non-terminal states and one terminal state.")
        if (len(nonterminal) != num_states - 1
                or set(nonterminal) != set(range(num_states)) - {terminal}):
            raise ValueError("Non-terminal state IDs must cover all full states except terminal.")
        rho = np.asarray(self.get_initial_state_distribution(), dtype=np.float64)
        if (rho.shape != (len(nonterminal), 1) or not np.isfinite(rho).all()
                or np.any(rho < 0) or not np.isclose(rho.sum(), 1.0)):
            raise ValueError("rho_0 must be a probability column vector over non-terminal states.")
        active = self.get_active_agents_per_state()
        if set(active) != set(nonterminal):
            raise ValueError("Active-agent mapping must contain exactly the non-terminal states.")
        for agents in active.values():
            if len(set(agents)) != len(agents) or any(i not in range(self.n_agents) for i in agents):
                raise ValueError("Active-agent indices must be unique and in range.")
        inputs = self.get_policy_inputs()
        states = np.asarray(inputs["state"])
        obs = np.asarray(inputs["obs"])
        avail = np.asarray(inputs["avail_actions"])
        if states.ndim != 2 or states.shape[0] != num_states:
            raise ValueError("State table must have shape [S, state_dim].")
        if obs.ndim != 3 or obs.shape[:2] != (num_states, self.n_agents):
            raise ValueError("Observation table must have shape [S, n_agents, obs_dim].")
        if avail.shape != (num_states, self.n_agents, self.n_actions):
            raise ValueError("Action mask table must have shape [S, n_agents, n_actions].")
        if (not np.isfinite(states).all() or not np.isfinite(obs).all()
                or not np.isin(avail, [0, 1]).all()
                or np.any(avail[nonterminal].sum(axis=-1) == 0)):
            raise ValueError("Policy inputs must be finite with an available action per agent/state.")

    def get_effective_action_rows(self) -> EffectiveActionRows:
        if self._rows is not None:
            return self._rows
        self.validate()
        nonterminal = self.get_non_terminal_states()
        active = {s: tuple(agents) for s, agents in self.get_active_agents_per_state().items()}
        counts = {s: prod(self.n_actions for _ in active[s]) for s in nonterminal}
        count = sum(counts.values())
        if count > self.max_rows:
            raise ValueError(
                f"Tabular dynamics would enumerate {count} rows, exceeding "
                f"tabular_max_rows={self.max_rows}. Use a structure-aware adapter "
                "or explicitly raise the limit for a small model."
            )
        state_indices = np.empty(count, dtype=np.int64)
        positions = np.empty(count, dtype=np.int64)
        joint_actions = np.zeros((count, self.n_agents), dtype=np.int64)
        actions, slices = {}, {}
        offset = 0
        for position, state in enumerate(nonterminal):
            size = counts[state]
            block = slice(offset, offset + size)
            tuples = np.asarray(list(product(range(self.n_actions), repeat=len(active[state]))),
                                dtype=np.int64).reshape(size, len(active[state]))
            state_indices[block] = state
            positions[block] = position
            if active[state]:
                joint_actions[block, list(active[state])] = tuples
            actions[state], slices[state] = tuples, block
            offset += size
        self._rows = EffectiveActionRows(state_indices, positions, joint_actions, active, actions, slices)
        return self._rows

    def get_effective_transitions_and_rewards(
        self, reward_oracle: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build P, E, r once, querying the unchanged oracle in one batch."""
        rows = self.get_effective_action_rows()
        nonterminal = self.get_non_terminal_states()
        transitions = np.asarray(self.get_transition_probabilities(
            rows.state_indices, rows.joint_actions), dtype=np.float64)
        count = len(rows.state_indices)
        if (transitions.shape != (count, self.get_num_states())
                or not np.isfinite(transitions).all() or np.any(transitions < 0)
                or not np.allclose(transitions.sum(axis=1), 1.0, atol=1e-12, rtol=0)):
            raise ValueError("Full transition rows must be finite probability distributions [K,S].")
        states = np.asarray(self.get_policy_inputs()["state"])[rows.state_indices]
        with th.no_grad():
            rewards = reward_oracle.evaluate(
                th.as_tensor(states, dtype=th.float64),
                th.as_tensor(rows.joint_actions, dtype=th.long),
            ).detach().cpu().numpy()
        if rewards.shape not in {(count,), (count, 1)} or not np.isfinite(rewards).all():
            raise ValueError("Reward oracle must return one finite scalar per effective row.")
        indicator = np.zeros((count, len(nonterminal)), dtype=np.float64)
        indicator[np.arange(count), rows.state_positions] = 1.0
        return transitions[:, nonterminal], indicator, rewards.astype(np.float64).reshape(-1, 1)

    def state_actions_to_row_indices(self, states, actions) -> th.Tensor:
        """Map full non-terminal state IDs [...] and joint actions [...,N] to rows.

        Returns a long tensor of shape [...] on the states' device. Active-agent
        order and transient state order match get_effective_action_rows();
        inactive actions do not enter the mixed-radix index. Lookup metadata is
        cached per device, with no Python loop over batch elements.
        """
        states = th.as_tensor(states)
        actions = th.as_tensor(actions, device=states.device)
        integer_dtypes = {th.uint8, th.int8, th.int16, th.int32, th.int64}
        if states.dtype not in integer_dtypes or actions.dtype not in integer_dtypes:
            raise ValueError("Row lookup requires integer state IDs and joint actions.")
        if actions.shape != (*states.shape, self.n_agents):
            raise ValueError("Joint actions must have shape [*state_shape, n_agents].")
        states, actions = states.long(), actions.long()
        if th.any((states < 0) | (states >= self.get_num_states())):
            raise ValueError("State IDs are outside the tabular model.")
        if th.any((actions < 0) | (actions >= self.n_actions)):
            raise ValueError("Action indices are outside the shared action slots.")
        if states.device not in self._row_lookup:
            rows = self.get_effective_action_rows()
            starts = np.full(self.get_num_states(), -1, dtype=np.int64)
            weights = np.zeros((self.get_num_states(), self.n_agents), dtype=np.int64)
            for state in self.get_non_terminal_states():
                starts[state] = rows.slices[state].start
                active = rows.active_agents[state]
                for column, agent in enumerate(active):
                    weights[state, agent] = self.n_actions ** (len(active) - column - 1)
            self._row_lookup[states.device] = (
                th.as_tensor(starts, device=states.device),
                th.as_tensor(weights, device=states.device),
            )
        starts, weights = self._row_lookup[states.device]
        offsets = starts[states]
        if th.any(offsets < 0):
            raise ValueError("Row lookup requires non-terminal states.")
        return offsets + (actions * weights[states]).sum(dim=-1)
