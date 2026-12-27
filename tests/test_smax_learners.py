"""Run the EPyMARL learners, evaluation and checkpoint paths against native SMAX."""

import logging
import sys
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch as th
import yaml

import run
from utils.logging import Logger
from utils.rl_utils import build_masks

requires_smax = pytest.mark.skipif(find_spec("jaxmarl") is None, reason="JaxMARL is optional")


def settings(algorithm):
    root = Path(run.__file__).parent / "config"
    params = {}
    for name in ("default", "envs/smax", f"algs/{algorithm}"):
        params.update(yaml.safe_load((root / f"{name}.yaml").read_text()))
    params["env_args"].update(seed=42, map_name="3m", max_steps=2)
    width = 2 if params["runner"] == "parallel" else 1
    params.update(batch_size_run=width, batch_size=width, buffer_size=width, t_max=0,
                  device="cpu", use_cuda=False, seed=42, save_model=False)
    return SimpleNamespace(**params)


@pytest.mark.parametrize("env, backend", [("smax", "subprocess"), ("gymma", "smax")])
def test_mismatched_backend_fails_before_worker_startup(env, backend):
    args = settings("mappo")
    args.env, args.parallel_backend = env, backend
    with pytest.raises(ValueError, match="env=smax with parallel_backend=smax"):
        run.run_sequential(args, Logger(logging.getLogger(__name__)))


@requires_smax
@pytest.mark.parametrize("algorithm", ["mappo", "maa2c", "coma", "ippo", "drmappo", "qmix", "iql"])
def test_smax_update(algorithm, monkeypatch):
    """One team loses an ally and reaches the deadline. The other wins in one step."""
    args = settings(algorithm)
    # Every marine is in range and a single hit removes its 9 HP. One move
    # covers 31.5 units, enough to hit the left wall from the allied spawn.
    args.env_args.update(map_width=100, map_height=100, enemy_shoots=False,
                         world_steps_per_env_step=1, time_per_step=10.0,
                         unit_type_health=[9.0] * 6, unit_type_attack_ranges=[100.0] * 6)
    args.test_nepisode = args.batch_size_run
    args.epochs = args.q_nstep = 1
    args.gamma = 0.5
    args.standardise_rewards = args.standardise_returns = False
    build = run.le_REGISTRY[args.learner]
    logger = Logger(logging.getLogger(__name__))

    def choose(inputs, mask, t_env, test_mode):
        # STOP is valid even for dead units and the final observation.
        actions = th.full(mask.shape[:2], 4, dtype=th.long)
        if mask.all():
            actions[0] = th.tensor([3, 6, 4])  # West into wall, shoot enemy 1, stop.
            if len(actions) == 2:
                actions[1] = th.tensor([5, 6, 7])  # One shot per enemy.
        elif mask[0, 2, 7]:
            actions[0, 2] = 7  # Shoot enemy 2 at the deadline.
        assert mask.gather(-1, actions.unsqueeze(-1)).all()
        return actions

    @th.no_grad()
    def initialise(mac, *params):
        nonlocal learner
        learner = build(mac, *params)
        for name in ("mac", "old_mac", "target_mac", "critic", "target_critic",
                     "mixer", "target_mixer", "rewards"):
            network = getattr(learner, name, None)
            if network is not None:
                for p in network.parameters():
                    p.zero_()
        if algorithm == "qmix":
            learner.mixer.hyper_w_1[-1].bias.fill_(1)
            learner.mixer.hyper_w_final[-1].bias.fill_(1)
            learner.target_mixer.V[-1].bias.fill_(2)
        elif algorithm == "iql":
            learner.target_mac.agent.fc2.bias.fill_(2)
        else:
            learner.target_critic.fc3.bias.fill_(2)
            if algorithm == "coma":
                learner.critic.fc3.bias[6] = 0.5
        mac.action_selector.select_action = choose
        learner.train = Mock(wraps=learner.train)
        return learner

    learner = None
    monkeypatch.setitem(run.le_REGISTRY, args.learner, initialise)
    run.run_sequential(args, logger)
    learner.train.assert_called_once()
    batch, steps, _ = learner.train.call_args.args
    n = args.batch_size_run
    assert steps == n + 1
    hit, win = 1 / 3, 2.0
    expected = th.tensor([[hit, hit, 0], [win, 0, 0]][:n])
    th.testing.assert_close(batch["reward"][..., 0], expected)
    assert batch["actions"][0, :2, :, 0].tolist() == [[3, 6, 4], [4, 4, 7]]
    assert batch["avail_actions"][0, 1, 0].tolist() == [0, 0, 0, 0, 1, 0, 0, 0]
    valid, bootstrap = build_masks(batch)
    assert valid[..., 0].tolist() == [[1, 1], [1, 0]][:n]
    assert bootstrap[..., 0].tolist() == [[1, 0], [0, 0]][:n]
    for prefix in ("", "test_"):
        assert logger.stats[prefix + "return_mean"][0][1] == pytest.approx(expected.sum().item() / n)
        assert logger.stats[prefix + "battle_won_mean"] == [(steps, (n - 1) / n)]

    # Only the first hit has a successor value of 2. Check the actual optimizer update.
    first = hit + args.gamma * 2
    assert learner.mac.agent.fc2.bias[6].item() > 0
    if algorithm in ("qmix", "iql"):
        assert logger.stats["loss"][0][1] == pytest.approx((first**2 + hit**2) / 2)
    elif algorithm == "coma":
        # COMA sums squared errors over agents. Q(6)=0.5 and action 6 is
        # taken once per team on step one, then becomes unavailable.
        loss = sum(2 * y**2 + (y - 0.5)**2 for y in (first, win)) + 3 * hit**2
        assert learner.critic.fc3.bias[6].item() > 0.5
        assert logger.stats["critic_loss"][0][1] == pytest.approx(loss / 3)
        assert logger.stats["advantage_mean"][0][1] == pytest.approx(0.5 * (2 - 6 / 8) / 9)
    else:
        assert learner.critic.fc3.bias.item() > 0
        # DRMAPPO fits the reward model backwards. Its first Adam step on
        # the last hit gives a baseline of lr_R for both initial transitions.
        baseline = args.lr_R if algorithm == "drmappo" else 0
        targets = (first - baseline, hit, win - baseline)
        assert logger.stats["critic_loss"][0][1] == pytest.approx(sum(t**2 for t in targets) / 3)
        assert logger.stats["advantage_mean"][0][1] == pytest.approx(sum(targets) / 3)


@requires_smax
def test_smax_initial_periodic_and_checkpoint_eval(monkeypatch, tmp_path):
    args = settings("mappo")
    args.local_results_path = str(tmp_path)
    args.unique_token = "smax"
    args.save_model = args.test_initial = True
    args.test_interval = 1
    args.batch_size_run = args.batch_size = args.buffer_size = 10
    runner = run.r_REGISTRY[args.runner]
    rollout = runner.run
    calls = []

    def record(self, test_mode=False):
        actor = th.nn.utils.parameters_to_vector(self.mac.parameters()).detach()
        batch = rollout(self, test_mode)
        assert batch["avail_actions"].gather(-1, batch["actions"]).all()
        calls.append((test_mode, self.t_env, batch.batch_size, actor))
        return batch

    monkeypatch.setattr(runner, "run", record)
    for restore in (False, True):
        if restore:
            args.evaluate = True
            args.checkpoint_path = str(tmp_path / "models" / args.unique_token)
        logger = Logger(logging.getLogger(__name__))
        calls.clear()
        with th.random.fork_rng(devices=[]):
            th.random.default_generator.manual_seed(42)
            run.run_sequential(args, logger)
        assert len(calls) == (10 if restore else 21)
        if not restore:
            trained = calls[-1][-1]
            assert not th.equal(calls[0][-1], trained)
        checks = [20] if restore else [0, 20]
        assert logger.stats["test_ep_length_mean"] == [(step, 2) for step in checks]
        assert logger.stats["test_battle_won_mean"] == [(step, 0) for step in checks]
        for step in checks:
            evaluations = [(n, actor) for test, t, n, actor in calls if test and t == step]
            assert sum(n for n, _ in evaluations) == args.test_nepisode == 100
            expected = trained if step else calls[0][-1]
            assert all(th.equal(actor, expected) for _, actor in evaluations)


def test_smax_wandb_groups(monkeypatch):
    wandb = Mock()
    monkeypatch.setitem(sys.modules, "wandb", wandb)

    def group(seed, scenario):
        args = settings("mappo")
        args.seed = seed
        args.env_args.update(seed=seed, map_name=scenario)
        logger = Logger(logging.getLogger(__name__))
        logger.setup_wandb(vars(args), "team", "project", "offline")
        return wandb.init.call_args.kwargs["group"]

    assert group(42, "3m") == group(43, "3m") != group(43, "5m_vs_6m")
