"""Independent target calculations and frozen-batch checks through real PPO updates."""

from math import isfinite
from unittest.mock import Mock

import pytest
import torch

from components.episode_buffer import EpisodeBatch
from components.standarize_stream import RunningMeanStd
from controllers.basic_controller import BasicMAC
from controllers.mappo_gt_controller import GroundTruthMAPPOMAC
from learners.dae_mappo_gt import DAEMAPPOGTLearner
from learners.mappo_gt_learner import CollectedMAPPOLearner, DRMAPPOGTLearner
from learners.ppo_learner import PPOLearner
from run import run_sequential
from test_learnmaa2c_gt import Logger, arguments, mixed_batch, replay_scheme
from test_parallel_runner import config
from utils.rl_utils import build_masks


def reference(team, baseline, values, episodes, args):
    """Direct sum and the DAE recurrence at lambda=1 on each separate window."""
    expected = torch.zeros_like(baseline)
    gamma, beta = args.gamma, args.dae_beta
    for i, (length, terminal) in enumerate(episodes):
        for t in range(length):
            end = min(t + args.q_nstep, length)
            live = end < length or (args.add_value_last_step and not terminal)
            if live:
                expected[i, t] = gamma ** (end - t) * values[i, end]
            for k in range(end - t):
                expected[i, t] += gamma**k * (team[i, t + k] - beta**(k + 1) * baseline[i, t + k])

            gae = correction = 0
            for j in reversed(range(t, end)):
                successor = values[i, j + 1] if j + 1 < end or live else 0
                gae = team[i, j] + gamma * successor - values[i, j] + gamma * gae
                correction = beta * (baseline[i, j] + gamma * correction)
            torch.testing.assert_close(expected[i, t], values[i, t] + gae - correction)
    return expected


@pytest.mark.parametrize("nsteps", [0, 1, 2, 4, 7])
@pytest.mark.parametrize("add_last", [False, True])
def test_overlapping_windows_skip_padding_and_bootstrap_at_actual_successor(nsteps, add_last):
    learner = DAEMAPPOGTLearner.__new__(DAEMAPPOGTLearner)
    learner.args = arguments(dae_beta=.8, q_nstep=nsteps, add_value_last_step=add_last)
    episodes = [(1, True), (2, False), (4, True), (4, False)]
    filled = torch.zeros(4, 5, 1)
    terminated = torch.zeros_like(filled)
    values = torch.full((4, 5, 2), torch.nan, dtype=torch.double)
    team = torch.full((4, 4, 1), torch.nan, dtype=torch.double)
    baseline = torch.full_like(values[:, :-1], torch.nan)
    for i, (length, terminal) in enumerate(episodes):
        filled[i, :length + 1] = 1
        terminated[i, length - 1] = terminal
        values[i, :length + int(not terminal)] = torch.tensor([2., -3.])
        team[i, :length, 0] = torch.tensor([0., 0., 2., 1.])[:length]
        baseline[i, :length] = torch.tensor([[0., 1.], [1., -2.], [0., 1.], [0., 3.]])[:length]

    valid, bootstrap = build_masks({"filled": filled, "terminated": terminated})
    learner.agent_rewards = team - baseline
    actual = learner.nstep_returns(team.expand_as(baseline), valid, bootstrap, values, nsteps)
    torch.testing.assert_close(actual, reference(team, baseline, values, episodes, learner.args))
    if nsteps == 2:
        # The same unit baseline at j=1 gets 0.64, then 0.8 before discounting.
        assert actual[2, 0, 0].item() == pytest.approx(-.9 * .64 + .9**2 * 2)
        assert actual[2, 1, 0].item() == pytest.approx(-.8 + .9 * 2 + .9**2 * 2)


def frozen_batch(args, collected):
    source = mixed_batch(args)
    scheme = replay_scheme(3)
    scheme["behavior_probs"] = {"vshape": 3, "group": "agents"}
    if collected:
        scheme["collected_gt_reward"] = {"vshape": 3}
    batch = EpisodeBatch(scheme, source.groups, source.batch_size, source.max_seq_length)
    for key in (*replay_scheme(3), "filled"):
        batch[key].copy_(source[key])
    batch["avail_actions"][0, 2, 2, 1] = 0
    torch.manual_seed(17)
    mac = GroundTruthMAPPOMAC(batch.scheme, batch.groups, args)
    mac.init_hidden(batch.batch_size)
    # Keep the fixture's legal actions fixed and record their behavior policy.
    for t in range(batch.max_seq_length - 1):
        mac.select_actions(batch, t, t_env=0)
    p = batch["behavior_probs"][:, :-1]
    assert not p.requires_grad and p[0, 2, 2, 1] == 0
    # At the last stage only the third agent can affect the reward.
    team = batch["reward"][:, :-1]
    baseline = team.expand(-1, -1, 3).clone()
    baseline[:, :, 2] = 3 * p[:, :, 2, 2] * batch["state"][:, :-1, 2] * build_masks(batch)[0][:, :, 0]
    if collected:
        batch["collected_gt_reward"][:, :-1] = team - baseline
    return batch, team, baseline


def update(cls, args, batch):
    torch.manual_seed(17)
    controller = BasicMAC if cls is PPOLearner else GroundTruthMAPPOMAC
    learner = cls(controller(batch.scheme, batch.groups, args), batch.scheme, Logger(), args)
    targets, advantages = [], []
    returns = learner.nstep_returns
    critic_step = learner.train_critic_sequential

    def capture_returns(rewards, mask, bootstrap, values, nsteps):
        actual = returns(rewards, mask, bootstrap, values, nsteps)
        assert not actual.requires_grad
        targets.append((actual.clone(), values.clone()))
        return actual

    def capture_advantages(critic, target, batch, rewards, mask, bootstrap):
        v = critic(batch)[:, :-1, :, 0].detach()
        residual, stats = critic_step(critic, target, batch, rewards, mask, bootstrap)
        advantages.append(residual.detach())
        torch.testing.assert_close(advantages[-1], (targets[-1][0] - v) * mask)
        return residual, stats

    learner.nstep_returns = capture_returns
    learner.train_critic_sequential = capture_advantages
    if cls is DAEMAPPOGTLearner:
        learner._compute_agent_rewards = Mock(wraps=learner._compute_agent_rewards)
    learner.train(batch, 0, 0)
    if cls is DAEMAPPOGTLearner:
        learner._compute_agent_rewards.assert_called_once_with(batch)
        assert learner.agent_rewards is None
    assert len(targets) == len(advantages) == args.epochs
    return learner, targets, advantages


@pytest.mark.parametrize("collected", [False, True])
@pytest.mark.parametrize("standardise", [False, True])
@pytest.mark.parametrize("beta", [0., .8, 1.])
def test_ppo_inputs_and_endpoint_updates(collected, standardise, beta):
    args = arguments(dae_beta=beta, gt_reward="difference", epochs=4, eps_clip=.2,
                     standardise_rewards=standardise, use_rnn=True)
    batch, team, baseline = frozen_batch(args, collected)
    dae, targets, advantages = update(DAEMAPPOGTLearner, args, batch)
    if standardise:
        stats = RunningMeanStd(shape=(1,))
        stats.update(team)
        assert stats.mean > 0 and stats.count == dae.rew_ms.count
        team = (team - stats.mean) / stats.var.sqrt()
        baseline = (baseline - stats.mean) / stats.var.sqrt()
    for actual, values in targets:
        expected = reference(team, baseline, values, [(3, True), (2, False), (4, False)], args)
        torch.testing.assert_close(actual, expected)

    if beta in (0, 1):
        dr = CollectedMAPPOLearner if collected else DRMAPPOGTLearner
        other, other_targets, other_advantages = update(dr if beta else PPOLearner, args, batch)
        torch.testing.assert_close(targets, other_targets, atol=0, rtol=0)
        torch.testing.assert_close(advantages, other_advantages, atol=0, rtol=0)
        torch.testing.assert_close(dae.critic_params, other.critic_params, atol=0, rtol=0)
        torch.testing.assert_close(dae.agent_params, other.agent_params)


@pytest.mark.parametrize("beta", [-.1, 1.1, float("nan")])
def test_invalid_beta(beta):
    with pytest.raises(ValueError, match="dae_beta"):
        DAEMAPPOGTLearner(None, {}, Logger(), arguments(dae_beta=beta))


@pytest.mark.parametrize("oracle,key", [
    ("lbf", "lbforaging:Foraging-2s-9x9-3p-2f-coop-v3"),
    ("rware", "rware:rware-tiny-2ag-v2"),
])
def test_replay_preset_collects_oracle_inputs_and_completes_update(oracle, key):
    args = config("dae_mappo_gt", key)
    args.ground_truth_reward_oracle = oracle
    args.save_model = False
    logger = Logger()
    torch.manual_seed(args.seed)
    run_sequential(args, logger)
    for metric in ("critic_loss", "pg_loss", "test_return_mean"):
        assert isfinite(logger.stats[metric])


def test_presets_require_matching_oracle_and_recorded_policy():
    args = config("dae_mappo_gt", "StageGateMMDP-v0")
    vanilla = config("mappo", "StageGateMMDP-v0")
    for key in set(vars(vanilla)) - {"mac", "learner", "name"}:
        assert getattr(args, key) == getattr(vanilla, key)
    with pytest.raises(ValueError, match="ground_truth_reward_oracle"):
        run_sequential(args, Logger())
    args.ground_truth_reward_oracle = "stage_gate_mmdp"
    args.mac = "basic_mac"
    with pytest.raises(ValueError, match="recorded categorical"):
        run_sequential(args, Logger())
    native = config("dae_mappo_gt_vmas", "vmas-dispersion")
    native.gt_reward = "marginal"
    with pytest.raises(ValueError, match="gt_reward=difference"):
        run_sequential(native, Logger())
