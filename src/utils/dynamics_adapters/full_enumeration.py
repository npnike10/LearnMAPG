"""Full joint-action enumeration for any small registered tabular model."""

from .base import TabularDynamicsAdapter


class FullEnumerationDynamicsAdapter(TabularDynamicsAdapter):
    def __init__(self, args, model):
        super().__init__(args)
        self.model = model
        if (model.n_agents, model.n_actions) != (self.n_agents, self.n_actions):
            raise ValueError("Full-enumeration model and learner action dimensions differ.")

    def get_num_states(self):
        return self.model.get_num_states()

    def get_non_terminal_states(self):
        return self.model.get_non_terminal_states()

    def get_terminal_state(self):
        return self.model.get_terminal_state()

    def get_initial_state_distribution(self):
        return self.model.get_initial_state_distribution()

    def get_active_agents_per_state(self):
        return {s: list(range(self.n_agents)) for s in self.get_non_terminal_states()}

    def get_policy_inputs(self):
        return self.model.get_policy_inputs()

    def get_transition_probabilities(self, state_indices, joint_actions):
        return self.model.get_transition_probabilities(state_indices, joint_actions)

    def states_to_indices(self, state_batch):
        return self.model.states_to_indices(state_batch)

    def get_diagnostic_spec(self):
        return self.model.get_diagnostic_spec()

    def sample_rewards(self, states, joint_actions, next_states, rng, reward_oracle):
        return self.model.sample_rewards(states, joint_actions, next_states, rng, reward_oracle)
