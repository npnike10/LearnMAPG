"""Check the actual PPO critic input, including a five-player food collected by a subset."""
from itertools import product

import pytest
import torch

from components.episode_buffer import EpisodeBatch
from controllers.mappo_gt_controller import GroundTruthMAPPOMAC
from learners.mappo_gt_learner import MarginalMAPPOGTLearner
from learners.ppo_learner import PPOLearner
from test_learnmaa2c_gt import arguments, Logger, replay_scheme


@pytest.mark.parametrize("overrides,error", [
    ({"key": "Foraging-micro-4x4-2p-1f-coop-v3"}, "native LBF"),
    ({"key": "Foraging-unregistered-v3"}, "native LBF"),
    ({"pretrained_wrapper": "custom"}, "native LBF"),
    ({"players": 4}, "disagree"),
    ({"field_size": (12, 12)}, "disagree"),
    ({"normalize_reward": False}, "disagree"),
    ({"penalty": 0.1}, "zero penalty"),
    ({"min_player_level": [1, 0, 1]}, "positive-level"),
    ({"min_food_level": -1}, "positive food"),
])
def test_reject_incompatible_lbf_settings(overrides, error):
    args = arguments(n=3, n_actions=6, env_args={"key": "Foraging-10x10-3p-3f-v3", **overrides},
                     lbf_field_shape=(10, 10), lbf_reward_penalty=0., lbf_normalize_reward=True)
    with pytest.raises(ValueError, match=error):
        MarginalMAPPOGTLearner._lbf_settings(args)


@pytest.mark.parametrize("overrides,error", [
    ({"n_actions": 5}, "action space"),
    ({"lbf_reward_penalty": 0.1}, "zero penalty"),
    ({"reward_scalarisation": "mean"}, "summed team"),
    ({"use_lbf_ground_truth_reward": False}, "ground-truth LBF state"),
])
def test_reject_incompatible_lbf_rollout(overrides, error):
    args = arguments(n=3, n_actions=6, env_args={"key": "Foraging-10x10-3p-3f-v3"},
                     lbf_field_shape=(10, 10), lbf_reward_penalty=0., lbf_normalize_reward=True)
    vars(args).update(overrides)
    with pytest.raises(ValueError, match=error):
        MarginalMAPPOGTLearner._lbf_settings(args)


@pytest.mark.parametrize("task,side,positions,levels", [
    ("Foraging-2s-9x9-3p-2f-coop-v3", 9, [(4, 3), (4, 5), (3, 4)], [1, 1, 1]),
    ("Foraging-20x20-3p-5f-v3", 20, [(4, 3), (4, 5), (8, 7)], [1, 1, 2]),
    ("Foraging-7s-20x20-5p-3f-coop-v3", 20, [(4, 3), (7, 8), (4, 5), (9, 8), (1, 2)], [2, 2, 1, 1, 1]),
    ("Foraging-8s-25x25-8p-5f-v3", 25,
     [(4, 3), (4, 5), (1, 2), (3, 9), (9, 13), (7, 5), (7, 8), (9, 8)],
     [2, 1, 1, 1, 1, 1, 1, 2]),
])
def test_agent_targets_across_ppo_epochs(task, side, positions, levels, monkeypatch):
    n = len(levels)
    groups = {"agents": n}
    args = arguments(n=n, n_actions=6, env_args={"key": task}, epochs=4, eps_clip=.05,
                     standardise_rewards=True, lbf_field_shape=(side, side),
                     lbf_reward_penalty=0., lbf_normalize_reward=True)
    scheme = replay_scheme(n)
    scheme.update(avail_actions=dict(vshape=6, group="agents"), behavior_probs=dict(vshape=6, group="agents"),
                  lbf_field=dict(vshape=side**2), lbf_agent_positions=dict(vshape=(n, 2)),
                  lbf_agent_levels=dict(vshape=n), lbf_food_spawned=dict(vshape=1))
    load = torch.tensor(list(product([False, True], repeat=n)))
    batch = EpisodeBatch(scheme, groups, len(load), 2)
    batch["filled"].fill_(1)
    batch["avail_actions"].fill_(1)
    batch["lbf_agent_positions"][:] = torch.tensor(positions)
    batch["lbf_agent_levels"][:] = torch.tensor(levels)
    batch["lbf_field"][:, :, 4 * side + 4] = 3
    if n == 3 and side == 20:
        batch["lbf_field"][:, :, 4 * side + 4] = 1
        batch["lbf_field"][:, :, 8 * side + 8] = 2
    if n in (5, 8):
        batch["lbf_field"][:, :, 8 * side + 8] = 3
    batch["lbf_food_spawned"].fill_(6 if side == 9 else 9)
    batch["actions"][:, 0, :, 0] = load.long() * 5
    p = torch.linspace(.12, .84, n)
    batch["behavior_probs"][:, :, :, 5] = p
    batch["behavior_probs"][:, :, :, 0] = 1 - p
    if side == 9:
        team = .5 * load.all(-1).float()
    elif n == 3:
        team = ((load[:, 0] | load[:, 1]).float() + 2 * load[:, 2].float()) / 9
    elif n == 8:
        team = ((load[:, 0] & load[:, 1]).float() + (load[:, 6] & load[:, 7]).float()) / 3
    else:
        # Each pair has levels 2+1 at a different level-3 food. Agent 4
        # is away from both foods and can earn marginal reward while waiting.
        team = ((load[:, 0] & load[:, 2]).float() + (load[:, 1] & load[:, 3]).float()) / 3
    batch["reward"][:, 0, 0] = team

    expected = torch.zeros(len(load), n)
    for i in range(n):
        others = torch.arange(n) != i
        weights = torch.where(load, p, 1 - p)[:, others].prod(-1)
        expected[:, i] = ((load[:, i, None] == load[:, i]) * weights * team).sum(-1)

    learner = MarginalMAPPOGTLearner(GroundTruthMAPPOMAC(scheme, groups, args), scheme, Logger(), args)
    original = PPOLearner.train_critic_sequential
    observed = []
    def check(self, critic, target, episode, rewards, mask, bootstrap_mask):
        torch.testing.assert_close(rewards[:, 0], (expected - self.rew_ms.mean) / self.rew_ms.var.sqrt())
        assert not rewards.requires_grad
        observed.append(rewards.clone())
        return original(self, critic, target, episode, rewards, mask, bootstrap_mask)
    monkeypatch.setattr(PPOLearner, "train_critic_sequential", check)
    torch.testing.assert_close(learner.old_mac.forward(batch, 0), batch["behavior_probs"][:, 0])
    learner.train(batch, 1, 0)
    assert len(observed) == 4 and all(torch.equal(x, observed[0]) for x in observed)
    assert learner.rew_ms.count == pytest.approx(len(load) + .0001)
