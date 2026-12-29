"""Render the verified sweep inside its pinned worktree, without contacting W&B."""

import json
import os
from pathlib import Path
import sys

import yaml

from .config import HERE, RUNG_INDICES, load, revision, train_settings
from .verify import checked_sweep
from .worktrees import _write


def sections(path, *, machine, devices, threads):
    spec, values, base = checked_sweep(path)
    params = spec["parameters"]
    fixed = train_settings(values)
    inherited = {k: v for k, v in base.items() if k not in params}
    effective = {**inherited, **fixed}
    seeds = [values["tune_seed_a"], values["tune_seed_b"]]
    cutoffs = [i * fixed["test_interval"] for i in RUNG_INDICES]
    changes = {k: dict(default=base[k], used=v)
               for k, v in fixed.items() if k in base and base[k] != v}

    def take(*keys):
        return {k: fixed.pop(k) for k in keys if k in fixed}

    def setting(key):
        return fixed.pop(key) if key in fixed else inherited.pop(key)

    yield "protocol", dict(
        sweep=spec["name"], method=spec["method"], configurations=spec["run_cap"],
        training_seeds=seeds, **take("t_max", "batch_size_run", "save_model", "use_wandb",
                                     "wandb_project", "wandb_mode"))
    allocation = dict(
        name=machine, devices=["inherit" if d is None else d for d in devices],
        concurrent_agents=len(devices), concurrent_seed_processes=len(devices) * len(seeds),
        threads_per_seed=threads, storage=values["tune_backend"])
    if "cpu" in devices:
        allocation["cpu_note"] = "CPU slots hide GPUs even when use_cuda defaults to true."
    if values["tune_backend"] == "postgresql":
        allocation["storage_note"] = "All hosts share the same private TUNING_STORAGE_URL."
    yield "machine", allocation

    # Shared task presets can supply all env_args, even when the sweep overrides none.
    args = {k.removeprefix("env_args."): setting(k) for k in effective if k.startswith("env_args.")}
    env = dict(family=values["tune_family"], config=values["env-config"], env=setting("env"),
               env_args=args, **take("parallel_backend", "common_reward", "reward_scalarisation",
                                     "truncation_as_termination", "add_value_last_step"))
    if env["parallel_backend"] == "jumanji":
        env["note"] = "Fresh mazes. Cleaner supplies one team reward and bypasses scalarisation."
    elif env["parallel_backend"] == "smax":
        env["note"] = "HeuristicEnemySMAX supplies one team reward and bypasses scalarisation."
    yield "environment", env

    evaluation = dict(intervals_per_full_run=values["tune_intervals"],
                      **take("test_initial", "test_final", "test_interval", "test_nepisode", "test_greedy"))
    if effective["action_selector"] == "soft_policies":
        evaluation["actions"] = "Sample from the policy even when test_greedy is true."
    if env["parallel_backend"] == "smax":
        evaluation["win_rate_log"] = "test_battle_won_mean"
    if "test_seed" in fixed:
        count = evaluation["test_nepisode"]
        start = fixed.pop("test_seed")
        final = values["tune_final_test_seed"]
        evaluation["tuning_test_seeds"] = dict(first=start, last=start + count - 1)
        evaluation["final_test_seeds"] = dict(first=final, last=final + count - 1)
    if "tune_holdout_test_seed" in values:
        start = values["tune_holdout_test_seed"]
        evaluation["reserved_test_seeds"] = dict(first=start, last=start + values["tune_holdout_episodes"] - 1)
    evaluation["final_training_seeds"] = "Check separately with --final-seeds."

    algorithm = load(HERE / "algorithms" / (values["tune_algorithm"] + ".yaml"))
    yield "algorithm", dict(config=values["config"], learner=setting("learner"),
                            fixed=fixed, schedules=algorithm["schedules"])
    yield "search", {k: v for k, v in params.items() if "value" not in v}
    yield "evaluation", evaluation
    yield "pruning", dict(
        method="Optuna Hyperband", reduction_factor=values["tune_reduction_factor"],
        min_fraction=values["tune_min_fraction"], max_fraction=values["tune_max_fraction"],
        pruning_steps=cutoffs[:-1], selection_step=cutoffs[-1], wandb_pruning=False,
        score="Mean trapezoidal AUC of original team test_return_mean across training seeds",
        metric=spec["metric"]["name"], goal=spec["metric"]["goal"])
    yield "overrides", changes
    yield "inherited_defaults", inherited
    yield "provenance", dict(revision=revision(), protocol_id=values["tune_id"])


def render(path, **allocation):
    # Separate collapsible blocks, keeping short lists and distributions on one line.
    parts = ["# Review only. W&B uses sweep.yaml.\n"]
    for key, block in sections(path, **allocation):
        style = None if key in ("protocol", "machine", "search", "pruning", "overrides") else False
        parts.append(yaml.safe_dump({key: block}, sort_keys=False, default_flow_style=style, width=90))
    return "\n".join(parts)


if __name__ == "__main__":
    try:
        config = Path(os.environ["CFG"])
        _write(config.with_name("review.yaml"), render(config, **json.load(sys.stdin)))
    except (KeyError, ValueError, TypeError, OSError) as exc:
        raise SystemExit(f"Review failed: {exc}") from exc
