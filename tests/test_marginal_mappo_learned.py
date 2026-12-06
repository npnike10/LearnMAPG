import copy
from itertools import product

import torch

from components.episode_buffer import EpisodeBatch
from controllers.mappo_gt_controller import GroundTruthMAPPOMAC
from learners.mappo_gt_learner import MarginalMAPPOGTLearner
from learners.marginal_mappo_learned import MarginalMAPPOLearnedLearner, exact_marginals
from modules.rewards.dr_reinforceR_centralized_reward import CentralizedRewardNetwork
from test_learnmaa2c_gt import arguments, Logger, replay_scheme


def test_literal_marginals():
    torch.manual_seed(17)
    args = arguments()
    net = CentralizedRewardNetwork({"state": {"vshape": 4}, "actions_onehot": {"vshape": (3,)}}, args)
    states = torch.randn(2, 4)
    actions = torch.tensor([[0, 2, 1], [1, 1, 2]])
    probs = torch.tensor([[[1., 0, 0], [.2, 0, .8], [.1, .9, 0]],
                          [[.3, .4, .3], [0, 1., 0], [.7, .3, 0]]])
    expected = torch.zeros(2, 3)
    with torch.no_grad():
        for b, i in product(range(2), range(3)):
            for others in product(range(3), repeat=2):
                joint = list(others)
                joint.insert(i, actions[b, i].item())
                weight = 1.
                for j, action in enumerate(joint):
                    if j != i:
                        weight *= probs[b, j, action].item()
                expected[b, i] += weight * net.joint_reward(states[b], torch.tensor(joint))
    torch.testing.assert_close(exact_marginals(net.joint_reward, states, actions, probs, 7), expected)


def test_oracle_matches_gt_through_ppo(monkeypatch):
    torch.manual_seed(19)
    n = 3
    args = arguments(n_actions=6, env_args={"key": "Foraging-2s-9x9-3p-2f-coop-v3"},
                     lbf_field_shape=(9, 9), lbf_reward_penalty=0., lbf_normalize_reward=True,
                     standardise_rewards=True, epochs=4, eps_clip=.05, lr_R=.00043,
                     grad_norm_=1., joint_batch_size=128)
    scheme = replay_scheme(n)
    scheme.update(avail_actions=dict(vshape=6, group="agents"), behavior_probs=dict(vshape=6, group="agents"),
                  actions_onehot=dict(vshape=(6,), group="agents"), lbf_field=dict(vshape=81),
                  lbf_agent_positions=dict(vshape=(n, 2)), lbf_agent_levels=dict(vshape=n),
                  lbf_food_spawned=dict(vshape=1))
    groups = {"agents": n}
    batch = EpisodeBatch(scheme, groups, 2, 4)
    batch["filled"].fill_(1)
    batch["filled"][1, 2:] = 0
    batch["terminated"][1, 0] = 1
    batch["obs"].normal_()
    batch["state"].normal_()
    batch["avail_actions"].fill_(1)
    batch["lbf_field"][:, :, 40] = 3
    batch["lbf_agent_positions"][:] = torch.tensor([[4, 3], [3, 4], [4, 5]])
    batch["lbf_agent_levels"].fill_(1)
    batch["lbf_food_spawned"].fill_(6)
    batch["behavior_probs"].fill_(1/6)
    batch["actions"][:, 0] = 5
    batch["reward"][:, 0] = .5
    learners = []
    for cls in [MarginalMAPPOGTLearner, MarginalMAPPOLearnedLearner]:
        torch.manual_seed(12)
        learners.append(cls(GroundTruthMAPPOMAC(scheme, groups, args), scheme, Logger(), args))
    gt, learned = learners
    def oracle(states, actions):
        raw = .5 * (actions == 5).all(-1)
        return (raw - learned.rew_ms.mean) / learned.rew_ms.var.sqrt() + 0 * learned.rewards.fc3.bias
    monkeypatch.setattr(learned.rewards, "joint_reward", oracle)
    traces = []
    for learner in learners:
        trace = []
        original = learner.nstep_returns
        def capture(*args):
            targets = original(*args)
            trace.append(targets.clone())
            return targets
        monkeypatch.setattr(learner, "nstep_returns", capture)
        learner.train(batch, 1, 0)
        traces.append(torch.stack(trace))
    torch.testing.assert_close(*traces)
    for a, b in zip(gt.mac.parameters(), learned.mac.parameters()):
        torch.testing.assert_close(a, b)


def test_reverse_prefit_and_masked_updates():
    args = arguments(n_actions=3, epochs=4, eps_clip=.05, lr_R=.01, grad_norm_=1., joint_batch_size=7)
    scheme = replay_scheme(3)
    scheme.update(actions_onehot=dict(vshape=(3,), group="agents"), behavior_probs=dict(vshape=3, group="agents"))
    batch = EpisodeBatch(scheme, {"agents": 3}, 2, 3)
    batch["filled"].fill_(1)
    batch["filled"][1, 2] = 0
    batch["behavior_probs"].fill_(1/3)
    batch["state"].normal_()
    batch["reward"].normal_()
    learner = MarginalMAPPOLearnedLearner(GroundTruthMAPPOMAC(scheme, {"agents": 3}, args), scheme, Logger(), args)
    reference = copy.deepcopy(learner.rewards)
    optimizer = torch.optim.Adam(reference.parameters(), lr=args.lr_R)
    expected = torch.zeros(2, 2, 3)
    for t, count in [(1, 1), (0, 2)]:
        states = batch["state"][:count, t]
        actions = batch["actions"][:count, t, :, 0]
        probs = batch["behavior_probs"][:count, t]
        expected[:count, t] = exact_marginals(reference.joint_reward, states, actions, probs, 7)
        prediction = reference.joint_reward(states, actions)
        optimizer.zero_grad()
        (prediction - batch["reward"][:count, t, 0]).square().mean().backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), args.grad_norm_)
        optimizer.step()
    actual = learner.prepare_agent_rewards(batch, batch["reward"][:, :-1].expand(-1, -1, 3),
                                          torch.ones_like(expected), 0)
    torch.testing.assert_close(actual, expected)
    for fitted, target in zip(learner.rewards.parameters(), reference.parameters()):
        torch.testing.assert_close(fitted, target)
