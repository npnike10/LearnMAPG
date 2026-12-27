"""Validate the paper SMAX sweep and its evaluation metrics without training."""

import json
import logging
import shlex
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sacred.arg_parser import get_config_updates

from tuning import config, plan, verify


SWEEP = config.HERE / "sweeps/mappo_smax.yaml"


def test_reviewed_smax_sweep(monkeypatch, capsys):
    spec = config.load(SWEEP)
    assert spec == config.build("mappo", "smax", 10_000_000, [1000, 2000],
                                machine="titan", count=15)[0]
    fixed, base = verify.verify(spec)
    assert base["env"] == fixed["env-config"] == fixed["parallel_backend"] == "smax"
    assert base["env_args.max_steps"] == 100 and base["env_args.world_steps_per_env_step"] == 8
    assert fixed["env_args.map_name"] == "smacv2_5_units"
    assert fixed["config"] == "mappo" and fixed["use_rnn"] and fixed["standardise_rewards"]
    assert not base["standardise_returns"] and "test_seed" not in base
    assert (fixed["test_interval"], fixed["test_nepisode"], fixed["batch_size_run"]) == (250000, 100, 10)
    assert spec["metric"] == {"name": "final_mean_auc", "goal": "maximize"}
    assert set(spec["parameters"]) - set(fixed) == {"lr", "entropy_coef", "q_nstep", "eps_clip"}
    assert plan.resolve("mappo", "smax").devices == ["cpu"] * 5
    monkeypatch.setenv("WANDB_PROJECT", config.PROJECT)
    verify.review(SWEEP)
    text = capsys.readouterr().out
    assert "HeuristicEnemySMAX" in text and "native limit 100" in text
    assert "test_return_mean AUC" in text and "test_battle_won_mean" in text


def test_only_native_scenario_changes_for_transfer():
    pytest.importorskip("optuna")
    from tuning.report import final_commands

    spec = config.load(SWEEP)
    sample = dict(config.constants(spec), lr=.0003, entropy_coef=.003, q_nstep=5, eps_clip=.2)
    assert config.check_sample(sample) == spec
    command = config.training_command("python", sample, 1000)
    assert command[2:5] == ["--config=mappo", "--env-config=smax", "with"]
    updates, _ = get_config_updates(command[5:])
    assert updates.pop("env_args") == {"map_name": "smacv2_5_units"}
    assert updates.pop("seed") == 1000 and updates.pop("save_model") is False
    assert updates["target_update_interval_or_tau"] == .01
    assert "test_seed" not in updates and updates["t_max"] == 10_000_000
    final, = final_commands(sample, [3000])
    assert final.count("env_args.map_name=smacv2_5_units") == 1
    for n in (5, 10, 20):
        scenario = f"smacv2_{n}_units"
        tokens = shlex.split(final.replace("smacv2_5_units", scenario))
        assert tokens[:6] == ["EPYMARL_EVAL_INTERVALS=40", *command[:5]]
        actual, _ = get_config_updates(tokens[6:])
        assert actual == dict(updates, seed=3000, env_args={"map_name": scenario})


@pytest.mark.parametrize("key,value", [
    ("parallel_backend", "subprocess"), ("env_args.time_limit", 100),
    ("env_args.max_steps", 200), ("env_args.attack_mode", "random"),
])
def test_smax_rejects_overrides(monkeypatch, key, value):
    original = config.load

    def changed(path):
        data = original(path)
        if path.parent.name == "environments":
            data["fixed"][key] = value
        return data

    monkeypatch.setattr(config, "load", changed)
    with pytest.raises(ValueError, match="parallel_backend|env_args"):
        config.build("mappo", "smax", 10_000_000, [1000, 2000])


def test_smax_logs_win_rate_but_scores_team_return(monkeypatch):
    from runners.parallel_runner import ParallelRunner
    from utils.logging import Logger
    from utils.run_control import RunControl

    logger = Logger(logging.getLogger(__name__))
    wandb = Mock()
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    logger.setup_wandb(dict(name="mappo", env="smax", env_args=dict(map_name="smacv2_5_units")),
                       "team", config.PROJECT, "offline")
    runner = SimpleNamespace(args=SimpleNamespace(common_reward=True), logger=logger, t_env=0)
    ParallelRunner._log(runner, [2.] * 25 + [.5] * 75, dict(n_episodes=100, battle_won=25), "test_")
    logger.finish()
    logged, = wandb.init.return_value.log.call_args.args
    assert logged["test_battle_won_mean"] == .25
    assert logged["test_return_mean"] == .875
    channel = Mock()
    RunControl(250_000, channel, None).evaluated(0, logger)
    assert json.loads(channel.sendall.call_args.args[0]) == {"index": 0, "step": 0, "value": .875}
