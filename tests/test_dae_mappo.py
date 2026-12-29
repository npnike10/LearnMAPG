"""Numerical checks of the reward regression and its use in PPO."""

from copy import deepcopy

import pytest
import torch
from torch.nn import functional as F

from components.standarize_stream import RunningMeanStd
from controllers import REGISTRY as controllers
from learners.dae_mappo import DAEMAPPOLearner
from learners.dae_mappo_gt import DAEMAPPOGTLearner
from learners.ppo_learner import PPOLearner
from modules.rewards.dae import DAEReward
from test_dae_mappo_gt import frozen_batch, reference, update
from test_learnmaa2c_gt import Logger, arguments
from utils.rl_utils import build_masks


def settings(beta=.8, standardise=True, epochs=4):
    return arguments(dae_beta=beta, standardise_rewards=standardise, epochs=epochs,
                     eps_clip=.2, use_rnn=True, mac="recorded_mappo_mac",
                     batch_size_run=3, batch_size=3, buffer_size=3,
                     ground_truth_reward_oracle=None)


def learner_for(batch, args):
    torch.manual_seed(17)
    mac = controllers[args.mac](batch.scheme, batch.groups, args)
    return DAEMAPPOLearner(mac, batch.scheme, Logger(), args)


def stepwise(model, states, actions):
    """Independent per-agent construction of the authors' recurrent inputs."""
    outputs = []
    for i in range(actions.size(-1)):
        teammates = F.one_hot(actions, model.n_actions).float()
        teammates[:, :, i] = 0
        context = model.fc1(states)
        features = model.fc2(torch.cat([context, model.fc0(teammates.flatten(2))], -1))
        h = None
        steps = []
        for t, x in enumerate(features.split(1, dim=1)):
            if t and t % 10 == 0:
                h = h.detach()
            y, h = model.rnn(x, h)
            steps.append(model.v_out(model.norm(y)))
        outputs.append(torch.cat(steps, dim=1))
    return torch.stack(outputs, dim=2)


def test_focal_action_is_hidden_and_teammate_order_matters():
    torch.manual_seed(9)
    model = DAEReward(4, 3, 5)
    state = torch.randn(1, 2, 4)
    actions = torch.tensor([[[4, 2, 1], [2, 3, 0]]])
    before, _ = model(state, actions)
    actions[0, 0, 1] = 0
    after, _ = model(state, actions)
    torch.testing.assert_close(before[:, :, 1], after[:, :, 1])
    assert not torch.allclose(before[:, :, 0], after[:, :, 0])
    swapped, _ = model(state, actions.flip(-1))
    assert not torch.allclose(after[:, :, 1], swapped[:, :, 1])


def test_recurrent_fit_matches_stepwise_10_10_3_with_shorter_episodes():
    args = settings()
    batch, _, _ = frozen_batch(args, collected=False)
    learner = learner_for(batch, args)
    shape = (3, 23, 3)
    actions = torch.randint(3, shape)
    policy = torch.rand(*shape, 3).softmax(-1).requires_grad_()
    states = torch.randn(3, 23, 12)
    labels = torch.randn(3, 23, 1).expand(shape)
    mask = (torch.arange(23) < torch.tensor([[23], [11], [5]])).float()
    mask = mask.unsqueeze(-1).expand(shape)
    # Add a final observation without an outgoing transition.
    rollout = {"state": F.pad(states, (0, 0, 0, 1)),
               "actions": F.pad(actions, (0, 0, 0, 1)).unsqueeze(-1),
               "behavior_probs": F.pad(policy, (0, 0, 0, 0, 0, 1))}
    learner._prepare_rollout(rollout, labels, mask)
    assert not learner._baseline.requires_grad
    expected = []
    for model in deepcopy(learner.reward_models):
        pred = stepwise(model, states, actions)
        taken = pred.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        error = (taken - labels)[mask.bool()]
        loss = .5 * error.square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
        expected.append((pred.detach(), loss.detach(), [p.grad for p in model.parameters()]))
    mean = (expected[0][0] + expected[1][0]) / 2
    torch.testing.assert_close(learner._baseline, (policy.detach() * mean).sum(-1))
    learner._reward_losses = []
    learner._fit_rewards()
    for i, model in enumerate(learner.reward_models):
        torch.testing.assert_close(learner._reward_losses[i], expected[i][1])
        torch.testing.assert_close([p.grad for p in model.parameters()], expected[i][2])
    assert policy.grad is None


@pytest.mark.parametrize("standardise", [True, False])
@pytest.mark.parametrize("beta", [0., .8, 1.])
def test_ppo_uses_frozen_policy_expectation_on_every_epoch(beta, standardise):
    args = settings(beta, standardise)
    batch, team, _ = frozen_batch(args, collected=False)
    initial = learner_for(batch, args)
    with torch.no_grad():
        preds = [stepwise(model, batch["state"][:, :-1], batch["actions"][:, :-1, :, 0])
                 for model in initial.reward_models]
        assert not torch.equal(preds[0], preds[1])
        policy = batch["behavior_probs"][:, :-1]
        if beta == .8:
            # A recomputed actor policy would omit this exploration mixture.
            legal = batch["avail_actions"][:, :-1].float()
            policy.lerp_(legal / legal.sum(-1, keepdim=True).clamp_min(1), .25)
            assert policy[0, 2, 2, 1] == 0
        baseline = (policy * (preds[0] + preds[1]) / 2).sum(-1)
    learner, targets, advantages = update(DAEMAPPOLearner, args, batch)
    if standardise:
        stats = RunningMeanStd(shape=(1,))
        stats.update(team)
        assert stats.count == learner.rew_ms.count
        team = (team - stats.mean) / stats.var.sqrt()
    # update() also checks the actual masked advantage against each target
    # minus that epoch's pre-update value prediction.
    for actual, values in targets:
        expected = reference(team, baseline, values, [(3, True), (2, False), (4, False)], args)
        torch.testing.assert_close(actual, expected)
    for opt in learner.reward_optimizers:
        assert all(state["step"] == args.epochs for state in opt.state.values())
    if beta == 0:
        vanilla, vanilla_targets, vanilla_advantages = update(PPOLearner, args, batch)
        torch.testing.assert_close(targets, vanilla_targets, atol=0, rtol=0)
        torch.testing.assert_close(advantages, vanilla_advantages, atol=0, rtol=0)
        torch.testing.assert_close(learner.agent_params, vanilla.agent_params)
        torch.testing.assert_close(learner.critic_params, vanilla.critic_params)


@pytest.mark.parametrize("standardise", [True, False])
@pytest.mark.parametrize("beta", [.8, 1.])
def test_perfect_predictions_recover_gt(monkeypatch, beta, standardise):
    args = settings(beta, standardise)
    batch, team, _ = frozen_batch(args, collected=False)
    args.ground_truth_reward_oracle = "stage_gate_mmdp"
    _, gt_targets, gt_advantages = update(DAEMAPPOGTLearner, args, batch)
    args.ground_truth_reward_oracle = None
    stats = RunningMeanStd(shape=(1,))
    stats.update(team)
    forward = DAEReward.forward

    def perfect(model, states, actions, hidden):
        output, hidden = forward(model, states, actions, hidden)
        # On the final stage only agent 2's action 2 earns a reward.
        pay = 3 * states[..., 2]
        result = (pay * (actions[..., 2] == 2))[..., None, None].expand_as(output).clone()
        result[..., 2, :] = 0
        result[..., 2, 2] = pay
        if standardise:
            result = (result - stats.mean) / stats.var.sqrt()
        return result + 0 * output, hidden

    monkeypatch.setattr(DAEReward, "forward", perfect)
    _, targets, advantages = update(DAEMAPPOLearner, args, batch)
    torch.testing.assert_close(targets, gt_targets)
    torch.testing.assert_close(advantages, gt_advantages)


@pytest.mark.parametrize("last_reward", [0., .01, 3.])
def test_standardized_labels_and_no_second_scaling(last_reward):
    args = settings(epochs=1)
    batch, team, _ = frozen_batch(args, collected=False)
    team[0, 2] = last_reward
    stats = RunningMeanStd(shape=(1,))
    stats.update(team)
    labels = (team - stats.mean) / stats.var.sqrt()
    learner = learner_for(batch, args)
    with torch.no_grad():
        for model in learner.reward_models:
            model.v_out.weight.zero_()
            model.v_out.bias.fill_(.1)
    valid, _ = build_masks(batch)
    returns = learner.nstep_returns

    def check(rewards, mask, bootstrap, values, nsteps):
        actual = returns(rewards, mask, bootstrap, values, nsteps)
        baseline = torch.full_like(rewards, .1)
        expected = reference(labels, baseline, values, [(3, True), (2, False), (4, False)], args)
        torch.testing.assert_close(actual, expected)
        return actual

    learner.nstep_returns = check
    learner.train(batch, 0, 0)
    loss = .5 * (labels[valid.bool()] - .1).square().mean()
    assert learner.logger.stats["reward_loss"] == pytest.approx(loss.item())
