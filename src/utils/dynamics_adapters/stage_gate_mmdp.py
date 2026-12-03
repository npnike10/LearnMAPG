"""Exact StageGate model; only agent s affects a transition from stage s."""

import numpy as np
import torch as th

from .base import TabularDynamicsAdapter


class StageGateMMDPDynamicsAdapter(TabularDynamicsAdapter):
    def __init__(self, args):
        super().__init__(args)
        if self.n_actions != self.n_agents:
            raise ValueError("StageGate dynamics requires n_actions == n_agents.")
        if args.env != "gymma" or args.env_args.get("key") != "StageGateMMDP-v0":
            raise ValueError("StageGate dynamics requires gymma / StageGateMMDP-v0.")
        self.collection_horizon = args.env_args.get("time_limit")
        self.task_objective = getattr(args, "pg_diagnostics_objective", "discounted")

    def get_diagnostic_spec(self):
        # StageGate's limit is explicitly a collection cutoff, not task failure.
        if self.task_objective != "discounted":
            raise ValueError("StageGate's declared task objective is discounted with a collection cutoff.")
        return {"objective": "discounted", "collection_horizon": self.collection_horizon,
                "reward_mode": "deterministic", "boundary": "terminal_or_limit"}

    def get_num_states(self):
        return self.n_agents + 1

    def get_non_terminal_states(self):
        return list(range(self.n_agents))

    def get_terminal_state(self):
        return self.n_agents

    def get_initial_state_distribution(self):
        rho = np.zeros((self.n_agents, 1), dtype=np.float64)
        rho[0, 0] = 1.0
        return rho

    def get_active_agents_per_state(self):
        return {s: [s] for s in self.get_non_terminal_states()}

    def get_policy_inputs(self):
        obs = np.repeat(np.eye(self.get_num_states(), dtype=np.float32)[:, None, :],
                        self.n_agents, axis=1)
        return {
            "state": obs.reshape(self.get_num_states(), -1),
            "obs": obs,
            "avail_actions": np.ones((self.get_num_states(), self.n_agents, self.n_actions),
                                     dtype=np.int64),
        }

    def get_transition_probabilities(self, state_indices, joint_actions):
        state_indices = np.asarray(state_indices, dtype=np.int64)
        next_states = state_indices.copy()
        nonterminal = state_indices < self.n_agents
        selected = np.flatnonzero(nonterminal)
        stages = state_indices[nonterminal]
        next_states[nonterminal] += joint_actions[selected, stages] == stages
        transitions = np.zeros((len(state_indices), self.get_num_states()), dtype=np.float64)
        transitions[np.arange(len(state_indices)), next_states] = 1.0
        return transitions

    def states_to_indices(self, state_batch):
        num_states = self.get_num_states()
        if state_batch.shape[-1] != self.n_agents * num_states:
            raise ValueError("StageGate state must concatenate all agents' one-hot observations.")
        observations = state_batch.reshape(*state_batch.shape[:-1], self.n_agents, num_states)
        first = observations[..., 0, :]
        indices = first.argmax(dim=-1)
        expected = th.nn.functional.one_hot(indices, num_states).to(state_batch.dtype)
        if not th.allclose(observations, expected.unsqueeze(-2).expand_as(observations)):
            raise ValueError("Invalid StageGate state encoding (terminal/padding must be masked correctly).")
        return indices.long()
