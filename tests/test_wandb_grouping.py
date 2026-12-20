"""Grouping seed replicates must preserve each run's settings and metrics."""

from copy import deepcopy
import logging
import sys
from unittest.mock import Mock, call

from utils.logging import Logger


def test_wandb_groups_replicates_without_changing_run_data(monkeypatch):
    wandb = Mock()
    monkeypatch.setitem(sys.modules, "wandb", wandb)

    def group(seed, *, backend="vmas", agents=4, as_terminal=False, beta=None):
        # main.py sets both seed fields before the logger receives the config.
        config = {
            "name": "mappo",
            "env": "gymma",
            "env_args": {"key": "vmas-dispersion", "seed": seed, "n_agents": agents},
            "parallel_backend": backend,
            "truncation_as_termination": as_terminal,
            "seed": seed,
        }
        if beta is not None:
            config.update(name="dae_mappo_gt", dae_beta=beta)
        original = deepcopy(config)
        run = wandb.init.return_value = Mock()
        logger = Logger(logging.getLogger(__name__))
        logger.setup_wandb(config, "team", "project", "offline")
        logger.log_stat("test_return_mean", 1.5, 0)
        logger.log_stat("test_return_mean", 2.0, 100)
        logger.log_stat("pg_loss", 0.25, 100)
        logger.finish()

        options = wandb.init.call_args.kwargs
        assert config == options["config"] == original
        assert run.log.call_args_list == [
            call({"test_return_mean": 1.5}, step=0),
            call({"test_return_mean": 2.0, "pg_loss": 0.25}, step=100),
        ]
        return options["group"]

    baseline = group(42)
    assert baseline.startswith("mappo_gymma_vmas-dispersion_")
    assert group(43) == group(44) == baseline
    assert group(42, agents=5) != baseline
    assert group(42, backend="subprocess") != baseline
    assert group(42, as_terminal=True) != baseline
    assert group(42, beta=.8) == group(43, beta=.8)
    assert group(42, beta=.8) != group(42, beta=.2)
