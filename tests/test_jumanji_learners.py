"""Exercise both runner paths and learner updates with the real Cleaner simulator."""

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

requires_jumanji = pytest.mark.skipif(find_spec("jumanji") is None, reason="Jumanji is optional")


def settings(algorithm):
    root = Path(__file__).parents[1] / "src/config"
    params = {}
    for name in ("default", "envs/jumanji_cleaner", f"algs/{algorithm}"):
        params.update(yaml.safe_load((root / f"{name}.yaml").read_text()))
    params["env_args"].update(seed=42, size=4, num_agents=2, time_limit=2)
    width = 2 if params["runner"] == "parallel" else 1
    params.update(batch_size_run=width, batch_size=width, buffer_size=width, t_max=0,
                  device="cpu", use_cuda=False, seed=42, save_model=False)
    return SimpleNamespace(**params)


@pytest.mark.parametrize("env, backend", [("jumanji", "subprocess"), ("gymma", "jumanji")])
def test_mismatched_backend_fails_before_worker_startup(env, backend):
    args = settings("mappo")
    args.env, args.parallel_backend = env, backend
    with pytest.raises(ValueError, match="env=jumanji with parallel_backend=jumanji"):
        run.run_sequential(args, Logger(logging.getLogger(__name__)))


@requires_jumanji
@pytest.mark.parametrize("algorithm", ["mappo", "maa2c", "coma", "ippo", "drmappo", "qmix", "iql"])
def test_cleaner_update(algorithm, monkeypatch):
    """In a 2x2 maze, going together reaches the deadline and splitting wins early."""
    args = settings(algorithm)
    args.env_args["size"] = 2
    args.test_nepisode = args.batch_size_run
    args.epochs = args.q_nstep = 1
    args.gamma = 0.5
    args.standardise_rewards = args.standardise_returns = False
    build = run.le_REGISTRY[args.learner]
    logger = Logger(logging.getLogger(__name__))
    right, down = 1, 2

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
                learner.critic.fc3.bias[right] = 1

        select = mac.action_selector.select_action

        def choose(inputs, mask, t_env, test_mode):
            if test_mode:
                return select(inputs, mask, t_env, test_mode)
            # From the start take RIGHT, then the only legal route back.
            actions = mask.long().argmax(-1)
            if actions.size(0) == 2 and mask[..., right].all():
                actions[1, 1] = down
            return actions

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
    assert batch["reward"][:, :, 0].tolist() == [[0.5, -0.5, 0], [1.5, 0, 0]][:n]
    valid, bootstrap = build_masks(batch)
    assert valid[..., 0].tolist() == [[1, 1], [1, 0]][:n]
    assert bootstrap[..., 0].tolist() == [[1, 0], [0, 0]][:n]
    assert learner.mac.agent.fc2.bias[right].item() > 0

    # With successor value 2, targets are [1.5, -0.5] and [1.5] in the second world.
    if algorithm in ("qmix", "iql"):
        assert logger.stats["loss"][0][1] == pytest.approx(1.25)
    elif algorithm == "coma":
        # COMA sums squared errors over agents. Its uniform policy has three
        # RIGHT advantages of 0.5, one DOWN of -0.5 and two forced LEFTs of 0.
        assert learner.critic.fc3.bias[right].item() > 1
        assert logger.stats["critic_loss"][0][1] == pytest.approx(7 / 6)
        assert logger.stats["advantage_mean"][0][1] == pytest.approx(1 / 6)
    else:
        assert learner.critic.fc3.bias.item() > 0
        # DRMAPPO fits the reward model backwards. Its first Adam update
        # on -0.5 gives a baseline of -lr_R for the preceding transition.
        first = 1.5 + (args.lr_R if algorithm == "drmappo" else 0)
        assert logger.stats["critic_loss"][0][1] == pytest.approx((2 * first**2 + 0.25) / 3)
        assert logger.stats["advantage_mean"][0][1] == pytest.approx((2 * first - 0.5) / 3)


@requires_jumanji
def test_cleaner_periodic_and_checkpoint_eval(monkeypatch, tmp_path):
    args = settings("mappo")
    args.local_results_path = str(tmp_path)
    args.unique_token = "cleaner"
    args.save_model = True
    args.batch_size_run = args.batch_size = args.buffer_size = 10
    runner = run.r_REGISTRY[args.runner]
    rollout = runner.run
    calls = []

    def record(self, test_mode=False):
        actor = th.nn.utils.parameters_to_vector(self.mac.parameters()).detach()
        batch = rollout(self, test_mode)
        legal = batch["avail_actions"].gather(-1, batch["actions"])
        assert legal.all()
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
        assert len(calls) == (10 if restore else 11)
        assert sum(n for test, _, n, _ in calls if test) == args.test_nepisode == 100
        assert logger.stats["test_ep_length_mean"] == [(20, 2)]
        if not restore:
            trained = calls[1][-1]
            assert not th.equal(calls[0][-1], trained)
        assert all(t == 20 and th.equal(actor, trained) for test, t, _, actor in calls if test)


def test_cleaner_wandb_groups(monkeypatch):
    wandb = Mock()
    monkeypatch.setitem(sys.modules, "wandb", wandb)

    def group(seed, size):
        args = settings("mappo")
        args.seed = seed
        args.env_args.update(seed=seed, size=size)
        logger = Logger(logging.getLogger(__name__))
        logger.setup_wandb(vars(args), "team", "project", "offline")
        return wandb.init.call_args.kwargs["group"]

    assert group(42, 4) == group(43, 4) != group(43, 5)
