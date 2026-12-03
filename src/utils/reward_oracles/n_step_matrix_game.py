"""Exact, side-effect-free reward oracle for ``NStepMatrixGame-v0``."""

import torch as th


class NStepMatrixGameRewardOracle:
    """Evaluate the N-step matrix game's common reward from stored state/actions.

    Gymma stores state as the concatenation of the agents' identical one-hot
    timestep observations.  The first observation is therefore sufficient to
    recover the pre-action timestep.  This deliberately has no reference to a
    live environment, so it can evaluate replay-buffer counterfactuals.
    """

    def __init__(self, args):
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.reward_scalarisation = args.reward_scalarisation
        if self.reward_scalarisation not in {"sum", "mean"}:
            raise ValueError(
                "N-step matrix-game reward oracle supports only 'sum' or 'mean' "
                "common-reward scalarisation."
            )

    def evaluate(self, states, joint_actions):
        """Return one scalar common reward for each state/action pair.

        ``states`` has shape ``[K, state_dim]`` and ``joint_actions`` has
        shape ``[K, n_agents]``.  The result has shape ``[K]``.
        """
        if states.ndim != 2 or joint_actions.ndim != 2:
            raise ValueError("Expected flattened [K, ...] states and joint actions.")
        if joint_actions.size(-1) != self.n_agents:
            raise ValueError("Joint action does not contain one action per agent.")

        # The first agent's one-hot observation encodes the current timestep.
        timestep = states[:, : self.n_actions].argmax(dim=-1)
        current_actions = joint_actions.long().gather(1, timestep.unsqueeze(1)).squeeze(1)
        individual_reward = current_actions.to(states.dtype) - (self.n_actions - 1) / 2.0
        timestep_sign = 1.0 - 2.0 * (timestep.remainder(2).to(states.dtype))
        individual_reward = individual_reward * timestep_sign

        if self.reward_scalarisation == "sum":
            return individual_reward * self.n_agents
        return individual_reward
