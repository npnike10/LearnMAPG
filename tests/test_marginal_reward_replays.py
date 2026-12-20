"""Native LBF and warehouse replay checks for the rewards supplied to PPO."""
from copy import deepcopy
from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from components.episode_buffer import EpisodeBatch
from controllers.mappo_gt_controller import GroundTruthMAPPOMAC
from envs.gymma import GymmaWrapper
from learners.dae_mappo_gt import DAEMAPPOGTLearner
from learners.drmaa2c_gt_learner import DRMAA2CGTLearner
from learners.mappo_gt_learner import DRMAPPOGTLearner, MarginalMAPPOGTLearner
from learners.ppo_learner import PPOLearner
from main_marginal_rware import MarginalRwarePPO
from test_learnmaa2c_gt import arguments, Logger, replay_scheme
from utils.rl_utils import build_masks

CASES = json.loads(Path(__file__).with_name("fixtures").joinpath("marginal_reward_replays.json").read_text())


@pytest.mark.parametrize("case", CASES, ids=[c["task"] for c in CASES])
@pytest.mark.parametrize("difference", [False, True], ids=["marginal", "difference"])
def test_native_rewards_reach_critic(case, difference, monkeypatch):
    key = case["task"]
    warehouse = key.startswith("rware:")
    n = len(case["actions"][0])
    a = 5 if warehouse else 6
    env_args = {"key": key, **case.get("overrides", {})}
    # The additional DRMAA2C oracle supports normalized LBF only. Both PPO
    # variants read LBF state directly, including for unnormalized rewards.
    use_context = warehouse or (difference and env_args.get("normalize_reward", True))
    env = GymmaWrapper(**env_args, time_limit=500 if warehouse else 50, seed=case["seed"],
                       pretrained_wrapper=None, common_reward=True, reward_scalarisation="sum",
                       neural_reward_context=use_context)
    env.reset(seed=case["seed"])
    for count, active in case["prefix"]:
        joint = np.zeros(n, dtype=int)
        for i, action in active:
            joint[i] = action
        for _ in range(count):
            _, _, done, truncated, _ = env.step(joint)
            assert not (done or truncated)
    native = env._env.unwrapped
    rewards = {}

    def step(joint):
        k = tuple(joint)
        if k not in rewards:
            rewards[k] = sum(deepcopy(native).step(joint)[1])
        return rewards[k]

    acts = np.array([*case["actions"], case["actions"][int(warehouse)]])
    policies = np.eye(a)[acts]
    for i in case["vary"]:
        policies[-1, i] = np.arange(1, a + 1) / sum(range(1, a + 1))
    team = [step(j) for j in acts]
    np.testing.assert_allclose(team[:2], case["rewards"])
    expected = np.tile(team, (n, 1)).T.copy()
    for focal in range(n):
        varying = [i for i in case["vary"] if i != focal]
        value = 0.
        for alternative in product(range(a), repeat=len(varying)):
            j = acts[-1].copy()
            j[varying] = alternative
            value += step(j) * np.prod([policies[-1, i, u] for i, u in zip(varying, alternative)])
        expected[-1, focal] = value

    if difference:
        expected = np.zeros_like(expected)
        for row, joint in enumerate(acts):
            for focal in range(n):
                for action in np.flatnonzero(policies[row, focal]):
                    alt = joint.copy()
                    alt[focal] = action
                    expected[row, focal] += policies[row, focal, action] * (team[row] - step(alt))

    scheme = replay_scheme(n)
    scheme.update(avail_actions=dict(vshape=a, group="agents"), behavior_probs=dict(vshape=a, group="agents"))
    context = {} if warehouse else env.get_lbf_ground_truth_state()
    if use_context:
        context["reward_oracle_context"] = env.get_reward_oracle_context()
    for k, v in context.items():
        scheme[k] = dict(vshape=v.shape, dtype=torch.as_tensor(v).dtype)
    info = env.get_env_info()
    args = arguments(n=n, n_actions=a, env_args=env_args, epochs=4, eps_clip=.05,
                     ground_truth_reward_oracle="rware" if warehouse else "lbf",
                     standardise_rewards=not warehouse, save_model=False, lbf_field_shape=info.get("lbf_field_shape"),
                     lbf_reward_penalty=info.get("lbf_penalty"), lbf_normalize_reward=info.get("lbf_normalize_reward"),
                     reward_oracle_spec=env.neural_reward_spec)
    groups = {"agents": n}
    batch = EpisodeBatch(scheme, groups, len(acts), 2)
    batch["filled"].fill_(1)
    batch["avail_actions"].fill_(1)
    for k, v in context.items():
        batch[k][:] = torch.as_tensor(v)
    batch["actions"][:, 0, :, 0] = torch.tensor(acts)
    batch["reward"][:, 0, 0] = torch.tensor(team).float()
    batch["behavior_probs"][:, 0] = torch.tensor(policies)
    env.close()
    mac = GroundTruthMAPPOMAC(scheme, groups, args)
    cls = MarginalRwarePPO if warehouse else MarginalMAPPOGTLearner
    if difference:
        cls = DRMAPPOGTLearner
        # DAE must receive the same differences for every target offset.
        args.dae_beta = .8
        dae = DAEMAPPOGTLearner(mac, scheme, Logger(), args)
        torch.testing.assert_close(dae._compute_agent_rewards(batch)[:, 0], torch.tensor(expected).float(),
                                   atol=1e-6, rtol=1e-6)
    if difference and use_context:
        # Check the same counterfactuals against the simulator for DRMAA2C-GT.
        ac = DRMAA2CGTLearner(mac, scheme, Logger(), args)
        table = ac._counterfactual_rewards(batch, batch["actions"][:, :-1], build_masks(batch)[0])
        taken = table.gather(-1, batch["actions"][:, :-1]).squeeze(-1)
        baseline = (table * batch["behavior_probs"][:, :-1]).sum(-1)
        torch.testing.assert_close((taken - baseline)[:, 0], torch.tensor(expected).float(),
                                   atol=1e-6, rtol=1e-6)
    learner = cls(mac, scheme, Logger(), args)
    if cls is MarginalMAPPOGTLearner:
        # Force small, uneven chunks even for foods with only two loaders.
        torch.testing.assert_close(learner._compute_agent_rewards(batch)[:, 0], torch.tensor(expected).float())
        learner._max_food_patterns = 3
    original = PPOLearner.train_critic_sequential
    epochs = []

    def check(self, critic, target, episode, actual, mask, bootstrap_mask):
        ref = torch.tensor(expected).float()
        if self.args.standardise_rewards:
            ref = (ref if difference else ref - self.rew_ms.mean) / self.rew_ms.var.sqrt()
        torch.testing.assert_close(actual[:, 0], ref, atol=1e-6, rtol=1e-6)
        assert not actual.requires_grad
        epochs.append(1)
        return original(self, critic, target, episode, actual, mask, bootstrap_mask)

    monkeypatch.setattr(PPOLearner, "train_critic_sequential", check)
    learner.train(batch, 500, 0)
    assert len(epochs) == 4
