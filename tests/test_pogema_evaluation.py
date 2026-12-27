"""Exercise fixed POGEMA instances and sampled policies without training."""

from contextlib import closing, contextmanager
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml

from components.episode_buffer import EpisodeBatch
from components.transforms import OneHot
from controllers import REGISTRY as controllers
from learners.ppo_learner import PPOLearner
from run import _run_evaluation_batches, args_sanity_check, run_sequential
from runners import REGISTRY as runners
from utils.logging import Logger
from utils.rl_utils import build_masks

pogema = pytest.importorskip("pogema", minversion="2.0.0a0")
generate_map = pytest.importorskip("pogema_toolbox.generators.random_generator").generate_map


def settings(algorithm="mappo", seed=42, n=8):
    root = Path(__file__).parents[1] / "src/config"
    params = {}
    for name in ("default", f"envs/pogema_lifelong_random_{n}", f"algs/{algorithm}"):
        params.update(yaml.safe_load((root / f"{name}.yaml").read_text()))
    params["env_args"]["seed"] = seed
    params.update(seed=seed, device="cpu", use_cuda=False, save_model=False)
    return SimpleNamespace(**params)


@contextmanager
def rollout(args):
    runner = runners[args.runner](args, Logger(logging.getLogger(__name__)))
    try:
        info = runner.get_env_info()
        args.n_agents, args.n_actions = info["n_agents"], info["n_actions"]
        args.state_shape = info["state_shape"]
        scheme = {
            "state": {"vshape": args.state_shape},
            "obs": {"vshape": info["obs_shape"], "group": "agents"},
            "actions": {"vshape": (1,), "group": "agents", "dtype": torch.long},
            "avail_actions": {"vshape": (5,), "group": "agents", "dtype": torch.int},
            "reward": {"vshape": (1,)},
            "terminated": {"vshape": (1,), "dtype": torch.uint8},
        }
        groups, pre = {"agents": args.n_agents}, {"actions": ("actions_onehot", [OneHot(5)])}
        full = EpisodeBatch(scheme, groups, 1, 1, preprocess=pre).scheme
        mac = controllers[args.mac](full, groups, args)
        runner.setup(scheme, groups, pre, mac)
        yield runner, full
    finally:
        runner.close_env()
        for worker in getattr(runner, "ps", []):
            worker.join(timeout=5)


def native_start(seed):
    grid = generate_map(dict(width=21, height=21, obstacle_density=.2, seed=seed))
    config = pogema.GridConfig(map=grid, num_agents=8, obs_radius=5, on_target="restart",
                               collision_system="soft", observation_type="POMAPF", integration=None)
    with closing(pogema.pogema_v0(config)) as env:
        env.reset(seed=seed)
        return torch.tensor(env.get_state(), dtype=torch.float32)


def record_tests(monkeypatch, runner_type):
    original = runner_type.run
    starts, actions = [], []

    def record(self, test_mode=False):
        batch = original(self, test_mode=test_mode)
        if test_mode:
            starts.append(batch["state"][:, 0].clone())
            actions.append(batch["actions"].clone())
        return batch

    monkeypatch.setattr(runner_type, "run", record)
    return starts, actions


@pytest.mark.parametrize("base", [0, 1_000_000])
@torch.no_grad()
def test_same_100_scenarios_across_algorithms_seeds_and_checkpoints(base, monkeypatch, tmp_path):
    # Shorten only the episode length for this 100-instance protocol test.
    expected = torch.stack([native_start(base + i) for i in range(100)])
    assert len({row[-961:].numpy().tobytes() for row in expected}) == 100
    args = settings()
    args.test_seed = base
    args.env_args["time_limit"] = 2
    starts, actions = record_tests(monkeypatch, runners["parallel"])
    with rollout(args) as (runner, scheme):
        policy = PPOLearner(runner.mac, scheme, runner.logger, args)
        path = tmp_path / "80"
        path.mkdir()
        policy.save_models(str(path))
        for t in (0, 80):
            runner.t_env = t
            rng = torch.get_rng_state()
            _run_evaluation_batches(args, runner)
            assert torch.equal(rng, torch.get_rng_state())
            assert runner.t_env == t and not runner.test_returns
            assert torch.equal(torch.cat(starts), expected)
            starts.clear()
        assert len(runner.logger.stats["test_return_mean"]) == 2
        first = torch.cat(actions[:10])
        assert torch.equal(first, torch.cat(actions[10:]))
        actions.clear()

    # Restore a real untrained policy through the normal checkpoint-only path.
    args.checkpoint_path, args.evaluate = str(tmp_path), True
    args.buffer_size = args.batch_size_run
    log = Logger(logging.getLogger(__name__))
    run_sequential(args, log)
    assert torch.equal(torch.cat(starts), expected)
    assert torch.equal(torch.cat(actions), first)
    assert log.stats["test_ep_length_mean"] == [(80, 2)]
    assert not log.stats["pg_loss"]

    other = settings("qmix", seed=103)
    other.test_seed = base
    other.env_args["time_limit"] = 2
    starts, _ = record_tests(monkeypatch, runners["episode"])
    with rollout(other) as (runner, _):
        _run_evaluation_batches(other, runner)
        assert torch.equal(torch.cat(starts), expected)
        assert len(runner.logger.stats["test_return_mean"]) == 1


@pytest.mark.parametrize("runner_name,size", [("episode", 1), ("parallel", 2), ("parallel", 10)])
@torch.no_grad()
def test_training_instances_and_policy_draws_independent_of_evaluation(runner_name, size):
    args = settings()
    args.runner, args.batch_size_run, args.test_nepisode = runner_name, size, max(4, 2 * size)
    args.env_args["time_limit"] = 3
    base = (args.seed + 1) * 2**30
    with rollout(args) as (runner, _):
        before = runner.run()
        rng = torch.get_rng_state()
        _run_evaluation_batches(args, runner)
        after = runner.run()
        assert runner.t_env == 6 * size
        starts = torch.cat([x["state"][:, 0] for x in (before, after)])
        expected = torch.stack([native_start(base + i) for i in range(2 * size)])
        assert torch.equal(starts, expected)
        # Restore the step and action RNG, skip evaluation and collect again.
        runner.t_env = 3 * size
        torch.set_rng_state(rng)
        repeat = runner.run()
        for key in ("state", "obs", "actions", "reward"):
            assert torch.equal(after[key], repeat[key])


@torch.no_grad()
def test_full_ppo_rollout_retains_sampled_actions_and_final_bootstrap(monkeypatch):
    args = settings(n=32)
    args.batch_size_run = 2
    torch.manual_seed(42)
    with rollout(args) as (runner, scheme):
        learner = PPOLearner(runner.mac, scheme, runner.logger, args)
        select = runner.mac.action_selector.select_action
        draws, likelihoods = [], []

        def capture(probs, *a, **kw):
            act = select(probs, *a, **kw)
            draws.append(act.clone())
            likelihoods.append(probs.gather(-1, act.unsqueeze(-1)))
            return act

        monkeypatch.setattr(runner.mac.action_selector, "select_action", capture)
        batch = runner.run()
        actions = batch["actions"][:, :-1]
        assert torch.equal(actions.squeeze(-1), torch.stack(draws[:-1], 1))
        assert torch.equal(actions.squeeze(-1), batch["actions_onehot"][:, :-1].argmax(-1))
        learner.old_mac.init_hidden(batch.batch_size)
        old = torch.stack([learner.old_mac.forward(batch, t) for t in range(256)], 1)
        assert torch.equal(old.gather(-1, actions), torch.stack(likelihoods[:-1], 1))
        assert batch["avail_actions"].all()
        valid, bootstrap = build_masks(batch)
        assert valid.sum() == bootstrap.sum() == runner.t_env == 512

        n = args.n_agents
        state = batch["state"]
        actor = runner.mac._build_inputs(batch, 0).reshape(2, n, -1)
        critic, _, _ = learner.critic._build_inputs(batch, t=0)
        assert actor.shape[-1] == 246 + n and torch.equal(actor[:, :, :-n], batch["obs"][:, 0])
        assert torch.equal(critic[:, 0, :, :-n], state[:, 0, None].expand(-1, n, -1))
        positions = state[:, :, :2*n].reshape(2, 257, n, 2)
        goals = state[:, :-1, 2*n:4*n].reshape(2, 256, n, 2)
        blocked = (positions[:, 1:] == positions[:, :-1]).all(-1) & (actions.squeeze(-1) != 0)
        assert blocked.any()
        delivered = (positions[:, 1:] == goals).all(-1).sum(-1)
        assert torch.equal(delivered, batch["reward"][:, :-1, 0])
        mean = delivered.sum().item() / 2
        assert mean > 0
        for key, value in (("return", mean), ("pogema_avg_throughput", mean / 256),
                           ("pogema_deliveries_per_agent", mean / n)):
            assert runner.logger.stats[key + "_mean"] == [(512, value)]


@pytest.mark.parametrize("change", [{"test_seed": -1}, {"test_seed": 2**30 - 99},
                                     {"batch_size_run": 12}, {"test_nepisode": 0},
                                     {"batch_size_run": 10.0}, {"test_nepisode": 100.0}])
def test_invalid_protocol_rejected_before_workers(change):
    config = {**vars(settings()), **change}
    args = SimpleNamespace(**args_sanity_check(config, logging.getLogger(__name__)))
    with pytest.raises(ValueError, match="seed|test_nepisode"):
        runners["parallel"](args, None)


def test_wandb_groups_replicates_with_the_same_evaluation_set(monkeypatch):
    wandb = Mock()
    monkeypatch.setitem(sys.modules, "wandb", wandb)

    def group(seed, base):
        args = settings(seed=seed)
        args.test_seed = base
        Logger(logging.getLogger(__name__)).setup_wandb(vars(args), "team", "project", "offline")
        return wandb.init.call_args.kwargs["group"]

    assert group(42, 0) == group(52, 0) != group(52, 1_000_000)
