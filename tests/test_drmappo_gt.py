"""Counterfactuals on a state-only oracle with a stochastic observed reward."""
import torch

from components.episode_buffer import EpisodeBatch
from controllers.mappo_gt_controller import GroundTruthMAPPOMAC
from learners.mappo_gt_learner import DRMAPPOGTLearner
from test_learnmaa2c_gt import Logger, arguments, replay_scheme


def test_difference_uses_recorded_policy_and_observed_reward():
    args = arguments(n=3, ground_truth_reward_oracle="stage_gate_mmdp")
    scheme = replay_scheme(3)
    scheme["behavior_probs"] = {"vshape": 3, "group": "agents"}
    groups = {"agents": 3}
    batch = EpisodeBatch(scheme, groups, 2, 3)
    batch["filled"][0, :2] = 1
    batch["state"][0, 0, 2] = 1  # Final stage. Agent 2 earns team reward 3 for action 2.
    batch["actions"][0, 0, :, 0] = torch.tensor([1, 0, 2])
    batch["behavior_probs"][0, 0] = torch.tensor([[0., 1., 0.], [.5, .5, 0.], [.75, 0., .25]])
    batch["reward"][0, 0] = 4.  # Realized reward differs from the oracle's conditional mean.
    learner = DRMAPPOGTLearner(GroundTruthMAPPOMAC(scheme, groups, args), scheme, Logger(), args)
    rewards = learner._compute_agent_rewards(batch)
    expected = torch.zeros_like(rewards)
    expected[0, 0] = torch.tensor([1., 1., 3.25])
    torch.testing.assert_close(rewards, expected)
