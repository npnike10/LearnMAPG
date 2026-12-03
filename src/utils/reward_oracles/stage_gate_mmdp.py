"""Exact reward oracle for ``StageGateMMDP-v0``."""

import torch as th


class StageGateMMDPRewardOracle:
    """Evaluate Stage-Gate common rewards from stored states and actions."""

    def __init__(self, args) -> None:
        """Initialize the oracle from the resolved experiment arguments."""
        self.n_agents: int = args.n_agents
        self.n_actions: int = args.n_actions
        self.obs_dim: int = self.n_agents + 1
        self.reward_scalarisation: str = args.reward_scalarisation
        if self.reward_scalarisation not in {"sum", "mean"}:
            raise ValueError(
                "Stage-Gate reward oracle supports only 'sum' or 'mean' "
                "common-reward scalarisation."
            )
        if self.n_actions != self.n_agents:
            raise ValueError(
                "Stage-Gate reward oracle requires one action per stage."
            )

    def evaluate(self, states: th.Tensor, joint_actions: th.Tensor) -> th.Tensor:
        """Return one scalar common reward for each state/action pair.

        Parameters
        ----------
        states : torch.Tensor
            Flattened states with shape ``[K, n_agents * (n_agents + 1)]``.
        joint_actions : torch.Tensor
            Integer joint actions with shape ``[K, n_agents]``.
        """
        if states.ndim != 2 or joint_actions.ndim != 2:
            raise ValueError("Expected flattened [K, ...] states and joint actions.")
        if states.size(0) != joint_actions.size(0):
            raise ValueError("States and joint actions must have the same batch size.")
        if states.size(1) < self.obs_dim:
            raise ValueError("State does not contain a complete stage observation.")
        if joint_actions.size(1) != self.n_agents:
            raise ValueError("Joint action does not contain one action per agent.")

        stage_observations = states[:, : self.obs_dim]
        stage = stage_observations.argmax(dim=-1)

        # DRMAA2C-GT evaluates whole replay tensors before its loss mask is
        # applied. Those tensors can therefore include a terminal successor
        # state (stage == n_agents) and zero-padded rows. Neither represents
        # an actionable pre-transition state. Clamp only for the gather's
        # safety, then exclude such rows from receiving reward.
        valid_nonterminal = (stage_observations.sum(dim=-1) > 0) & (
            stage < self.n_agents
        )
        safe_stage = stage.clamp(max=self.n_agents - 1)
        active_actions = joint_actions.long().gather(
            1, safe_stage.unsqueeze(1)
        ).squeeze(1)
        successful_transition = valid_nonterminal & (stage == self.n_agents - 1) & (
            active_actions == self.n_agents - 1
        )
        reward = successful_transition.to(dtype=states.dtype)
        if self.reward_scalarisation == "sum":
            reward = reward * self.n_agents
        return reward
