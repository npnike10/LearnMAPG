"""Exercise the real PPO surrogate and critic target, including legacy tail bootstraps."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import yaml

from components.episode_buffer import EpisodeBatch
from controllers.basic_controller import BasicMAC
from learners.dae_nstep_mappo_gt import (
    DAENStepMAPPOGTLearner, DifferenceGTLearner, MarginalGTLearner, conditional_rewards,
)
from learners.ppo_learner import PPOLearner
from utils.reward_oracles.micro_lbf import MicroLBFRewardOracle


def frozen_batch():
    scheme = {k: {"vshape": shape} for k, shape in
              [("state", 18), ("obs", (2, 9)), ("reward", 1), ("terminated", 1),
               ("avail_actions", (2, 6)), ("behavior_probs", (2, 6))]}
    scheme["actions"] = {"vshape": (2, 1), "dtype": torch.long}
    batch = EpisodeBatch(scheme, {}, 2, 5)
    # Row zero collects at t=1. Row one waits through the time limit at t=3.
    batch["filled"][0, :3] = 1
    batch["filled"][1] = 1
    batch["terminated"][0, 1] = 1
    batch["state"][:] = torch.tensor([1, 1, 2, 1, 0, 1, 1, 2, 1] * 2)
    batch["obs"][:] = batch["state"].reshape(2, 5, 2, 9)
    batch["avail_actions"][..., [0, 5]] = 1
    batch["behavior_probs"][..., 0] = torch.tensor([.4, .7])
    batch["behavior_probs"][..., 5] = torch.tensor([.6, .3])
    batch["actions"][:, :, 1] = 5
    batch["actions"][0, 1] = 5
    batch["reward"][0, 1] = 1
    batch["actions"][1, 2, 1] = 0
    return batch


def execute(kind, beta, standardized):
    torch.manual_seed(27)
    cfg = Path(__file__).resolve().parents[1] / "src/config"
    options = yaml.safe_load((cfg / "default.yaml").read_text())
    options.update(yaml.safe_load((cfg / "algs/dae_nstep_mappo_gt.yaml").read_text()))
    options.update(dae_beta=beta, standardise_rewards=standardized, use_cuda=False,
                   n_agents=2, n_actions=6, epochs=1, gamma=.9, q_nstep=2)
    args = SimpleNamespace(**options)
    batch = frozen_batch()
    scheme = dict(batch.scheme, obs={"vshape": 9})
    mac = BasicMAC(scheme, {}, args)
    learner = kind(mac, scheme, SimpleNamespace(log_stat=lambda *x: None), args)
    # Constant (different) current and target values make boundary behavior visible.
    for critic, bias in [(learner.critic, .25), (learner.target_critic, .5)]:
        for p in critic.parameters():
            p.data.zero_()
        critic.fc3.bias.data.fill_(bias)
    evidence = {}
    make_target = learner.nstep_returns
    def capture_target(*inputs):
        target = make_target(*inputs)
        evidence["target"] = target.detach().clone()
        return target
    def capture_surrogate(surr1, surr2):
        # Unchanged policy, one epoch, hence unit ratio on every unmasked transition.
        evidence["actor"] = surr1.detach().clone()
        return torch.minimum(surr1, surr2)
    with patch.object(learner, "nstep_returns", capture_target), patch.object(torch, "min", capture_surrogate):
        learner.train(batch, 0, 0)
    return evidence


@pytest.mark.parametrize("standardized", [False, True])
@pytest.mark.parametrize("beta,reference", [(0., PPOLearner), (1., DifferenceGTLearner)])
def test_endpoints(beta, reference, standardized):
    result = execute(DAENStepMAPPOGTLearner, beta, standardized)
    other = execute(reference, beta, standardized)
    for key in ("target", "actor"):
        torch.testing.assert_close(result[key], other[key], atol=1e-6, rtol=1e-6)
    assert result["actor"][0, 2:].count_nonzero() == 0


def test_overlapping_starts():
    result = execute(DAENStepMAPPOGTLearner, .8, False)
    # Row one focal baselines [.6,.6,0,.6]. All four realized rewards are zero.
    expected = torch.tensor([-.8*.6 - .9*.64*.6 + .9**2*.5,
                             -.8*.6 - .9*.64*0 + .9**2*.5,
                             -.8*0 - .9*.64*.6 + .9**2*.5,
                             -.8*.6 + .9*.5])
    torch.testing.assert_close(result["target"][1, :, 0], expected)
    torch.testing.assert_close(result["actor"][1, :, 0], expected - .25)


def test_oracle_direction():
    batch = frozen_batch()
    oracle = MicroLBFRewardOracle(SimpleNamespace(reward_scalarisation="sum"))
    batch["actions"][0, 0, 0] = 5
    batch["actions"][0, 0, 1] = 0
    for t, expected in [(1, (1, .6, .4, .3)), (0, (0, 0, 0, .3))]:
        reward = oracle.evaluate(batch["state"][0:1, t], batch["actions"][0:1, t, :, 0])[0]
        baseline = conditional_rewards(batch, oracle)[0, t, 0]
        marginal = conditional_rewards(batch, oracle, average_teammates=True)[0, t, 0]
        torch.testing.assert_close(torch.stack([reward, baseline, reward-baseline, marginal]),
                                   torch.tensor(expected, dtype=torch.float32))


def test_standardized_interior_target():
    batch = frozen_batch()
    rewards = batch["reward"][:, :-1]
    # Same initial population (mean=0, variance=1, count=1e-4) as main.
    count = rewards.numel()
    mean = rewards.mean() * count / (count + 1e-4)
    variance = (1e-4 + count * rewards.var() +
                rewards.mean().square() * 1e-4 * count / (count + 1e-4)) / (count + 1e-4)
    zero_reward = -mean / variance.sqrt()
    b = (.6 - mean) / variance.sqrt()
    expected = zero_reward - .8*b + .9*(zero_reward - .64*b) + .9**2*.5
    actual = execute(DAENStepMAPPOGTLearner, .8, True)
    torch.testing.assert_close(actual["target"][1, 0, 0], expected)
    torch.testing.assert_close(actual["actor"][1, 0, 0], expected - .25)


def test_masked_collection_distribution_is_used_directly():
    from main_dae_nstep import CollectionMAC
    batch = frozen_batch()
    mac = CollectionMAC.__new__(CollectionMAC)
    probs = torch.tensor([[[.4, 0, 0, 0, 0, .6], [.7, 0, 0, 0, 0, .3]]],
                         requires_grad=True).expand(2, -1, -1)
    mac.forward = lambda *args, **kwargs: probs
    batch["behavior_probs"][:, 0].zero_()
    actions = mac.select_actions(batch, 0, 0)
    recorded = batch["behavior_probs"][:, 0]
    torch.testing.assert_close(recorded, probs.detach())
    assert batch["avail_actions"][:, 0].gather(-1, actions[..., None]).all()
    assert not recorded.requires_grad

    class RecordingOracle(MicroLBFRewardOracle):
        def evaluate(self, states, actions):
            assert ((actions == 0) | (actions == 5)).all()
            return super().evaluate(states, actions)
    result = conditional_rewards(batch, RecordingOracle(SimpleNamespace(reward_scalarisation="sum")))
    assert not result.requires_grad
    assert result[0, 0, 0].item() == pytest.approx(.6)


def test_marginal_ppo_target():
    result = execute(MarginalGTLearner, 0, False)
    # Before focal LOAD its marginal is zero. At t=1, averaging teammate LOAD gives .3.
    torch.testing.assert_close(result["target"][0, :2, 0], torch.tensor([.9*.3, .3]))
    torch.testing.assert_close(result["actor"][0, :2, 0], torch.tensor([.9*.3, .3]) - .25)


@pytest.mark.parametrize("third_position,remaining", [((4, 5), 2), ((4, 5), 1), ((8, 8), 2)])
def test_regular_lbf_targets_match_simulator(third_position, remaining):
    from itertools import product
    import numpy as np
    from envs.gymma import GymmaWrapper
    from learners.dae_nstep_mappo_gt import ReplayLBFOracle

    env = GymmaWrapper(key="lbforaging:Foraging-2s-9x9-3p-2f-coop-v3", time_limit=50,
                       pretrained_wrapper=None, seed=17, common_reward=True, reward_scalarisation="sum")
    native = env._env.unwrapped
    actions = torch.tensor(list(product(range(6), repeat=3)))
    native_rewards = []
    try:
        for joint in actions:
            for player in native.players:
                player.position = None
            env.reset(seed=17)
            food = sum(player.level for player in native.players)
            native.field.fill(0)
            native.field[4, 4] = food
            if remaining == 2:
                native.field[1, 1] = food
            for player, pos in zip(native.players, [(4, 3), (3, 4), third_position]):
                player.position = pos
            native._gen_valid_moves()
            if not native_rewards:
                state = env.get_lbf_ground_truth_state()
            native_rewards.append(env.step(joint.tolist())[1])
    finally:
        env.close()
    n = len(actions)
    probs = torch.tensor([[.1, .1, .1, .1, .1, .5], [.2, .1, .1, .1, .2, .3], [.1, .1, .1, .2, .1, .4]])
    batch = dict(filled=torch.ones(n, 2, 1), state=torch.zeros(n, 2, 1),
                 actions=actions[:, None, :, None].expand(-1, 2, -1, -1),
                 avail_actions=torch.ones(n, 2, 3, 6), behavior_probs=probs.expand(n, 2, -1, -1))
    for key, array in state.items():
        batch[key] = torch.as_tensor(array).expand(n, 2, *np.shape(array))
    args = SimpleNamespace(lbf_field_shape=(9, 9), lbf_reward_penalty=0., lbf_normalize_reward=True,
                           reward_scalarisation="sum", gamma=.99, dae_beta=.2,
                           standardise_rewards=True, add_value_last_step=True)
    oracle = ReplayLBFOracle(args)
    baseline = conditional_rewards(batch, oracle, context_keys=oracle.context_keys)
    table = torch.tensor(native_rewards, dtype=torch.float32).reshape(6, 6, 6)
    assert (table.max() > 0).item() == (third_position == (4, 5))
    expected = torch.zeros_like(baseline)
    for row, joint in enumerate(actions.tolist()):
        for agent in range(3):
            index = list(joint)
            index[agent] = slice(None)
            expected[row, 0, agent] = table[tuple(index)] @ probs[agent]
    torch.testing.assert_close(baseline, expected)
    learner = DAENStepMAPPOGTLearner.__new__(DAENStepMAPPOGTLearner)
    learner.args, learner.expectation = args, baseline
    learner.rew_ms = SimpleNamespace(mean=torch.tensor(.1), var=torch.tensor(.25))
    rewards = table.reshape(n, 1, 1).expand(-1, 1, 3)
    targets = learner.nstep_returns((rewards-.1)/.5, torch.ones_like(rewards), torch.zeros(n, 2, 3), 5)
    torch.testing.assert_close(targets, (rewards-.1)/.5 - .2*(expected-.1)/.5)
