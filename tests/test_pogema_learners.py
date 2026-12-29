"""Check POGEMA training, evaluation, and saved policies through EPyMARL."""

import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch as th
import yaml

from components.episode_buffer import ReplayBuffer
from components.transforms import OneHot
from controllers import REGISTRY as controllers
from learners import REGISTRY as learners
from run import run_sequential
from runners import REGISTRY as runners
from utils.logging import Logger
from utils.rl_utils import build_masks

pytest.importorskip("pogema", minversion="2.0.0a0")


def settings(algorithm, runner):
    root = Path(__file__).parents[1] / "src/config"
    params = {}
    for name in ("default", "envs/pogema", f"algs/{algorithm}"):
        params.update(yaml.safe_load((root / f"{name}.yaml").read_text()))
    params["env_args"].update(seed=42, time_limit=3)
    params.update(runner=runner, batch_size_run=2 if runner == "parallel" else 1,
                  batch_size=2, buffer_size=2, device="cpu", use_cuda=False, seed=42)
    return SimpleNamespace(**params)


@pytest.fixture(scope="module", params=["episode", "parallel"])
def rollout(request):
    """Both agents go right in row 0. In row 1 only agent 0 goes right."""
    args = settings("mappo", request.param)
    args.env_args.update(size=5, num_agents=2, density=0.0, obs_radius=2,
                         agents_xy=[[1, 1], [2, 1]], targets_xy=[[1, 2], [2, 3]])
    runner = runners[args.runner](args, Logger(logging.getLogger(__name__)))
    try:
        info = runner.get_env_info()
        scheme = {
            "state": {"vshape": info["state_shape"]},
            "obs": {"vshape": info["obs_shape"], "group": "agents"},
            "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
            "avail_actions": {"vshape": (info["n_actions"],), "group": "agents", "dtype": th.int},
            "reward": {"vshape": (1,)},
            "terminated": {"vshape": (1,), "dtype": th.uint8},
        }
        groups = {"agents": info["n_agents"]}
        preprocess = {"actions": ("actions_onehot", [OneHot(info["n_actions"])])}
        replay = ReplayBuffer(scheme, groups, args.buffer_size, info["episode_limit"] + 1,
                              preprocess=preprocess)

        def select(batch, t_ep, bs=slice(None), **kwargs):
            right = 4 if t_ep == 0 else 0
            actions = th.tensor([[right, 4 if t_ep < 2 else 0], [right, 0]])
            start = replay.episodes_in_buffer
            return actions[start:start + batch.batch_size][bs]

        policy = SimpleNamespace(select_actions=select, action_selector=None,
                                 init_hidden=lambda batch_size: None)
        runner.setup(scheme, groups, preprocess, policy)
        for _ in range(args.buffer_size // args.batch_size_run):
            replay.insert_episode_batch(runner.run())
        assert runner.t_env == 5
    finally:
        runner.close_env()
        for worker in getattr(runner, "ps", []):
            worker.join(timeout=5)

    batch = replay.sample(args.batch_size)
    valid, bootstrap = build_masks(batch)
    assert valid[..., 0].tolist() == [[1, 1, 0], [1, 1, 1]]
    assert bootstrap[..., 0].tolist() == [[1, 0, 0], [1, 1, 1]]
    assert batch["reward"][..., 0].tolist() == [[1, 1, 0, 0], [1, 0, 0, 0]]
    assert batch["avail_actions"][:, 1, 0].tolist() == [[1, 0, 0, 0, 0]] * 2
    assert batch["avail_actions"][1, 3, 1].all()  # Live successor at cutoff.
    return request.param, batch


@pytest.mark.parametrize("algorithm", ["mappo", "maa2c", "ippo", "coma", "qmix", "iql"])
def test_pogema_update(algorithm, rollout):
    runner, batch = rollout
    args = settings(algorithm, runner)
    args.n_agents, args.n_actions, args.state_shape = 2, 5, batch["state"].shape[-1]
    args.epochs = args.q_nstep = 1
    args.gamma = 0.5
    args.standardise_rewards = args.standardise_returns = False
    logger = Logger(logging.getLogger(__name__))
    mac = controllers[args.mac](batch.scheme, batch.groups, args)
    learner = learners[args.learner](mac, batch.scheme, logger, args)
    with th.no_grad():
        for name in ("mac", "old_mac", "target_mac", "critic", "target_critic", "mixer", "target_mixer"):
            network = getattr(learner, name, None)
            if network is not None:
                for param in network.parameters():
                    param.zero_()
        if algorithm == "qmix":
            # Positive mixing weights allow a gradient to reach the agent Q head.
            learner.mixer.hyper_w_1[-1].bias.fill_(1)
            learner.mixer.hyper_w_final[-1].bias.fill_(1)
            learner.target_mixer.V[-1].bias.fill_(2)
        elif algorithm == "iql":
            learner.target_mac.agent.fc2.bias.fill_(2)
        else:
            learner.target_critic.fc3.bias.fill_(2)
            if algorithm == "coma":
                learner.critic.fc3.bias[4] = 1

    learner.train(batch, t_env=5, episode_num=2)
    # At gamma 1/2 and successor value 2 the targets are [2,1] and [2,1,1].
    assert mac.agent.fc2.bias[4].item() > 0
    if algorithm in ("qmix", "iql"):
        assert logger.stats["loss"][0][1] == pytest.approx(11 / 5)
    else:
        assert learner.critic.fc3.bias[0].item() > 0
        # COMA predicts 1 for RIGHT and 0 otherwise, and sums errors over agents.
        # Its uniform policy has four RIGHT advantages of .8, three WAITs
        # worth -.2 and three forced waits worth zero.
        coma = algorithm == "coma"
        assert logger.stats["critic_loss"][0][1] == pytest.approx(12 / 5 if coma else 11 / 5)
        assert logger.stats["advantage_mean"][0][1] == pytest.approx(0.26 if coma else 7 / 5)


def test_learned_drmappo_update(rollout):
    """Check a distinct reward LR on real POGEMA transitions, including padding."""
    runner, batch = rollout
    args = settings("drmappo", runner)
    args.n_agents, args.n_actions, args.state_shape = 2, 5, batch["state"].shape[-1]
    args.lr, args.lr_R = .0002, .0008
    args.target_update_interval_or_tau = .01
    logger = Logger(logging.getLogger(__name__))
    mac = controllers[args.mac](batch.scheme, batch.groups, args)
    learner = learners[args.learner](mac, batch.scheme, logger, args)

    original = batch["reward"].clone()
    learner.train(batch, t_env=5, episode_num=2)
    assert th.equal(batch["reward"], original)
    for optimizer, rate, steps in (
        (learner.rewards_optimiser, args.lr_R, 3),  # Three valid time indices.
        (learner.agent_optimiser, args.lr, 4),
        (learner.critic_optimiser, args.lr, 4),
    ):
        assert optimizer.param_groups[0]["lr"] == rate
        assert {state["step"].item() for state in optimizer.state.values()} == {steps}
    for key in ("rewards_r_loss", "pg_loss", "critic_loss"):
        assert th.isfinite(th.tensor(logger.stats[key][0][1]))


def test_periodic_and_checkpoint_evaluation(tmp_path, monkeypatch):
    args = settings("mappo", "parallel")
    args.local_results_path = str(tmp_path)
    args.unique_token = "pogema"
    args.t_max = 0
    args.test_nepisode = 4
    original = runners["parallel"].run
    calls = []

    def record(self, test_mode=False):
        actor = th.nn.utils.parameters_to_vector(self.mac.parameters()).detach()
        batch = original(self, test_mode)
        calls.append((test_mode, self.t_env, batch["state"][:, 0], actor))
        return batch

    monkeypatch.setattr(runners["parallel"], "run", record)
    train = Logger(logging.getLogger(__name__))
    run_sequential(args, train)
    args.checkpoint_path = str(tmp_path / "models" / args.unique_token)
    args.evaluate = True
    restored = Logger(logging.getLogger(__name__))
    run_sequential(args, restored)

    assert [test for test, *_ in calls] == [False, True, True, True, True]
    assert {t for _, t, *_ in calls} == {6}
    # The workers receive distinct seeds and advance independently. Reloading
    # starts the world streams from their original seeds.
    for _, _, states, _ in calls:
        assert not th.equal(states[0], states[1])
    assert not th.equal(calls[1][2], calls[2][2])
    assert th.equal(calls[0][2], calls[3][2])
    assert th.equal(calls[1][2], calls[4][2])
    assert not th.equal(calls[0][3], calls[1][3])
    assert all(th.equal(actor, calls[1][3]) for *_, actor in calls[2:])
    assert train.stats["pg_loss"] and not restored.stats["pg_loss"]
    for log in (train, restored):
        assert len(log.stats["test_return_mean"]) == 1
        assert log.stats["test_return_mean"][0][1] == 4 * log.stats["test_pogema_isr_mean"][0][1]
        assert log.stats["test_ep_length_mean"] == [(6, 3)]


def test_wandb_groups_seeds_and_distinguishes_goal_modes(monkeypatch):
    wandb = Mock()
    monkeypatch.setitem(sys.modules, "wandb", wandb)

    def group(seed, mode):
        args = settings("mappo", "parallel")
        args.seed = seed
        args.env_args.update(seed=seed, on_target=mode)
        logger = Logger(logging.getLogger(__name__))
        logger.setup_wandb(vars(args), "team", "project", "offline")
        assert wandb.init.call_args.kwargs["config"]["env_args"]["seed"] == seed
        return wandb.init.call_args.kwargs["group"]

    assert group(42, "finish") == group(43, "finish") != group(43, "restart")
