"""Learned DAE-MAPPO collection and checkpoint contracts."""

from copy import copy
from math import isfinite
from unittest.mock import patch

import pytest
import torch

from controllers import REGISTRY as controllers
from learners.dae_mappo import DAEMAPPOLearner
from run import run_sequential
from test_dae_mappo_gt import frozen_batch
from test_learnmaa2c_gt import Logger, arguments, replay_scheme
from test_parallel_runner import config
from utils.rl_utils import build_masks


@pytest.mark.parametrize("task,backend", [
    ("StageGateMMDP-v0", "subprocess"),
    ("vmas-dropout", "vmas"),
])
def test_preset_adds_only_collection_probabilities_to_mappo_batch(task, backend):
    if backend == "vmas":
        pytest.importorskip("vmas")
    args = config("dae_mappo", task, n_agents=3)
    vanilla = config("mappo", task, n_agents=3)
    assert args.name == args.learner == "dae_mappo"
    assert args.mac == "recorded_mappo_mac"
    for key in vars(vanilla).keys() - {"mac", "name", "learner"}:
        assert getattr(args, key) == getattr(vanilla, key)

    args.parallel_backend = backend
    args.save_model = False
    logger = Logger()
    torch.manual_seed(args.seed)
    with patch.object(DAEMAPPOLearner, "train", autospec=True,
                      side_effect=DAEMAPPOLearner.train) as train:
        run_sequential(args, logger)
    train.assert_called_once()
    learner, batch = train.call_args.args[:2]
    assert set(batch.scheme) == set(replay_scheme(3)) | {"actions_onehot", "filled", "behavior_probs"}
    valid = build_masks(batch)[0].squeeze(-1).bool()
    policy = batch["behavior_probs"][:, :-1][valid]
    assert not policy.requires_grad
    torch.testing.assert_close(policy.sum(-1), torch.ones_like(policy[..., 0]))
    assert (policy.gather(-1, batch["actions"][:, :-1][valid]) > 0).all()
    assert len(learner.reward_models) == len(learner.reward_optimizers) == 2
    assert all(opt.state and opt.param_groups[0]["lr"] == args.lr for opt in learner.reward_optimizers)
    for metric in ("reward_loss", "critic_loss", "pg_loss", "test_return_mean"):
        assert isfinite(logger.stats[metric])


@pytest.mark.parametrize("key,value,message", [
    ("mac", "basic_mac", "recorded categorical"),
    ("agent_output_type", "q", "recorded categorical"),
    ("ground_truth_reward_oracle", "stage_gate_mmdp", "reward oracle"),
    ("gt_reward", "difference", "reward oracle"),
    ("use_lbf_ground_truth_reward", True, "reward oracle"),
    ("buffer_size", 4, "fresh rollouts"),
    ("batch_size", 1, "fresh rollouts"),
    ("batch_size_run", 1, "fresh rollouts"),
])
def test_rejects_incompatible_collection_settings(key, value, message):
    args = config("dae_mappo", "StageGateMMDP-v0", n_agents=3)
    args.save_model = False
    setattr(args, key, value)
    with pytest.raises(ValueError, match=message):
        run_sequential(args, Logger())


def training_state(learner):
    return {
        "actor": learner.agent_params,
        "critic": learner.critic.state_dict(),
        "target": learner.target_critic.state_dict(),
        "steps": (learner.critic_training_steps, learner.last_target_update_step),
        "rewards": learner.reward_models.state_dict(),
        "optimizers": [opt.state_dict() for opt in (
            learner.agent_optimiser, learner.critic_optimiser, *learner.reward_optimizers
        )],
        "reward_stats": vars(learner.rew_ms),
        "return_stats": vars(learner.ret_ms),
    }


def test_checkpoint_reproduces_next_update(tmp_path):
    args = arguments(mac="recorded_mappo_mac", ground_truth_reward_oracle=None,
                     batch_size_run=3, batch_size=3, buffer_size=3,
                     dae_beta=.6, epochs=2, eps_clip=.2, use_rnn=True,
                     standardise_rewards=True, standardise_returns=True,
                     target_update_interval_or_tau=2)
    batch, _, _ = frozen_batch(args, collected=False)

    def make_learner(seed, settings=args):
        torch.manual_seed(seed)
        mac = controllers[settings.mac](batch.scheme, batch.groups, settings)
        return DAEMAPPOLearner(mac, batch.scheme, Logger(), settings)

    original = make_learner(17)
    original.train(batch, t_env=9, episode_num=0)
    original.save_models(str(tmp_path))
    restored = make_learner(42)
    restored.load_models(str(tmp_path))
    torch.testing.assert_close(training_state(restored), training_state(original), atol=0, rtol=0)

    # This update crosses the hard target-copy boundary.
    for learner in (original, restored):
        learner.train(batch, t_env=18, episode_num=3)
    assert restored.last_target_update_step == 2
    torch.testing.assert_close(training_state(restored), training_state(original), atol=0, rtol=0)

    incompatible = copy(args)
    incompatible.standardise_rewards = False
    with pytest.raises(ValueError, match="normalization settings"):
        make_learner(42, incompatible).load_models(str(tmp_path))


def test_cuda_updates_both_reward_models():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    args = arguments(mac="recorded_mappo_mac", ground_truth_reward_oracle=None,
                     dae_beta=.8, epochs=1, eps_clip=.2, standardise_rewards=True)
    batch, _, _ = frozen_batch(args, collected=False)
    args.device, args.use_cuda = "cuda", True
    mac = controllers[args.mac](batch.scheme, batch.groups, args)
    learner = DAEMAPPOLearner(mac, batch.scheme, Logger(), args)
    learner.cuda()
    batch.to("cuda")
    before = [model.v_out.weight.detach().clone() for model in learner.reward_models]
    learner.train(batch, t_env=9, episode_num=0)
    for model, opt, old in zip(learner.reward_models, learner.reward_optimizers, before, strict=True):
        assert all(p.is_cuda and p in opt.state for p in model.parameters())
        assert not torch.equal(old, model.v_out.weight)
