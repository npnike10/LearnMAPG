"""Check a standalone sweep against its source presets without starting any jobs."""

import argparse
import os
from pathlib import Path
import shlex

from .config import HERE, PROJECT, canonical, check_seeds, constants, load, rebuild, revision, train_settings


def verify(spec, final_seeds=()):
    values = constants(spec)
    expected, base = rebuild(values)
    if canonical(spec) != canonical(expected):
        raise ValueError("Sweep differs from the protocol or training presets. Regenerate and review it.")
    check_seeds([values["tune_seed_a"], values["tune_seed_b"]], final_seeds)
    return values, base


def compare(first, other):
    """Require equal budgets and evaluation conditions within a family."""
    for key in ("tune_family", "env-config", "tune_count", "tune_seed_a", "tune_seed_b",
                "t_max", "test_interval", "test_nepisode", "batch_size_run", "parallel_backend",
                "truncation_as_termination", "add_value_last_step"):
        if first[key] != other[key]:
            raise ValueError(f"Family comparison differs on {key}")
    for key in ("test_seed", "tune_final_test_seed", "tune_holdout_test_seed", "tune_holdout_episodes"):
        if first.get(key) != other.get(key):
            raise ValueError(f"Family comparison differs on {key}")
    if {k: v for k, v in first.items() if k.startswith("env_args.")} != {
            k: v for k, v in other.items() if k.startswith("env_args.")}:
        raise ValueError("Family comparison differs on environment settings")


def profiles(values):
    machines = load(HERE / "machines.yaml")
    if values["tune_backend"] == "journal":
        name = values["tune_machine"]
        machines = {name: machines[name]}
    for name, profile in machines.items():
        overrides = profile.get("devices_by_family", {})
        if values["tune_family"] in overrides:
            profile["devices"] = overrides[values["tune_family"]]
        threads, devices = profile["threads"], profile["devices"]
        if (type(threads) is not int or threads < 1 or not isinstance(devices, list) or not devices
                or any(d is not None and d != "cpu" and (type(d) is not int or d < 0)
                       for d in devices)):
            raise ValueError(f"Invalid machine profile for {name}")
    return machines


def agent_environment(machine, device, threads):
    values = {}
    if device is not None:
        values.update(CUDA_DEVICE_ORDER="PCI_BUS_ID",
                      CUDA_VISIBLE_DEVICES="" if device == "cpu" else str(device))
    return dict(values, TUNING_MACHINE=machine, OMP_NUM_THREADS=str(threads),
                MKL_NUM_THREADS=str(threads))


def checked_sweep(path, final_seeds=(), comparisons=()):
    """Run the same checks for terminal output and pinned workspace reviews."""
    spec = load(path)
    values, base = verify(spec, final_seeds)
    for other in comparisons:
        compare(values, verify(load(other), final_seeds)[0])
    if os.getenv("WANDB_PROJECT") not in (None, "", PROJECT):
        raise ValueError(f"Conflicting WANDB_PROJECT. Source local.env with WANDB_PROJECT={PROJECT}.")
    if values["tune_backend"] == "postgresql":
        url = os.getenv("TUNING_STORAGE_URL")
        if url and not url.startswith(("postgresql://", "postgresql+psycopg://")):
            raise ValueError("TUNING_STORAGE_URL must point to PostgreSQL")
    return spec, values, base


def review(path, final_seeds=(), comparisons=(), sweep_id=None, *, commands=True):
    spec, values, base = checked_sweep(path, final_seeds, comparisons)
    if sweep_id and not sweep_id.isalnum():
        raise ValueError("Pass only the W&B sweep ID")
    t = values["t_max"]
    settings = train_settings(values)
    effective = {**base, **settings}
    schedules = load(HERE / "algorithms" / (values["tune_algorithm"] + ".yaml"))["schedules"]
    print(f"{spec['name']} | {PROJECT} | {revision()}\nProtocol {values['tune_id']}")
    task = effective.get("env_args.key") or effective.get("env_args.map_name")
    print(f"{values['config']} / {values['env-config']} | task {task}")
    if not any(k.startswith("env_args.") for k in spec["parameters"]):
        print(f"Shared task from src/config/envs/{values['env-config']}.yaml")
        print(canonical({k: v for k, v in effective.items() if k.startswith("env_args.")}))
    print(f"{spec['run_cap']} random configurations x seeds {values['tune_seed_a']}, "
          f"{values['tune_seed_b']} | storage {values['tune_backend']}")
    print(f"T={t} | every {t//40} from 0 | 100 episodes | 10 parallel environments")
    if effective["parallel_backend"] == "jumanji":
        print("Cleaner uses fresh mazes and one native team reward per step. "
              "The reward_scalarisation setting is unused.")
    if effective["parallel_backend"] == "smax":
        print(f"HeuristicEnemySMAX | native limit {effective['env_args.max_steps']} decisions | "
              "one team reward per step. Score test_return_mean AUC. "
              "Log test_battle_won_mean as evaluation win rate.")
    if "test_seed" in values:
        start, final = values["test_seed"], values["tune_final_test_seed"]
        offset = values["test_nepisode"] - 1
        print(f"Fixed evaluation seeds {start}–{start + offset} for tuning, "
              f"{final}–{final + offset} for final runs.")
    if "tune_holdout_test_seed" in values:
        holdout = values["tune_holdout_test_seed"]
        print(f"Reserved {holdout}–{holdout + values['tune_holdout_episodes'] - 1} "
              "for optional evaluation of final policies.")
    print(f"Hyperband (factor 2) at {t//8}, {t//4}, finish {t//2}. "
          "Maximize paired original team return AUC. No W&B pruning.")
    print(f"Schedule review: {schedules}")
    if effective["action_selector"] == "soft_policies":
        print(f"{values['tune_algorithm'].upper()} evaluation samples actions from the policy.")
    print("Search distributions")
    for key, dist in spec["parameters"].items():
        if "value" not in dist:
            print(f"  {key}: {dist}")
    print("Fixed settings (previous values from EPyMARL)")
    for key, value in sorted(settings.items()):
        diff = f" (was {base.get(key)!r})" if base.get(key) != value else ""
        print(f"  {key}={value!r}{diff}")
    print("Other inherited settings")
    print(canonical({k: v for k, v in base.items() if k not in spec["parameters"]}))
    if not final_seeds:
        print("Final seed independence remains to be checked with --final-seeds.")
    if not os.getenv("WANDB_ENTITY"):
        print("Set WANDB_ENTITY before launch.")
    preflight = ""
    if values["tune_backend"] == "postgresql":
        print("All machines require the same private TUNING_STORAGE_URL (PostgreSQL).")
        preflight = "python -m tuning.check_assignment --storage-only && "
    else:
        print("Use one local filesystem on the selected machine for TUNING_JOURNAL_DIR.")
    if not commands:
        return
    if not sweep_id:
        print(f'Create manually once: python -m wandb sweep --entity "${{WANDB_ENTITY:?}}" '
              f'--project {PROJECT} {shlex.quote(str(path))}')
        print("Set SWEEP_ID to the returned ID. Run each chosen agent in its own terminal.")
    for name, profile in profiles(values).items():
        threads = profile["threads"]
        print(f"{name}: {2*len(profile['devices'])} seed processes, "
              f"{threads} CPU thread(s) per process. Verify capacity before use.")
        for device in profile["devices"]:
            env = agent_environment(name, device, threads)
            prefix = " ".join(f"{k}={v}" for k, v in env.items())
            print(f'{preflight}{prefix} python -m wandb agent "${{WANDB_ENTITY:?}}/{PROJECT}/{sweep_id or "${SWEEP_ID:?}"}"')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("--compare", type=Path, nargs="+", default=[])
    parser.add_argument("--final-seeds", nargs="+", type=int, default=[])
    parser.add_argument("--sweep-id")
    parser.add_argument("--review-only", action="store_true", help="Omit launch commands")
    args = parser.parse_args()
    try:
        review(args.sweep, args.final_seeds, args.compare, args.sweep_id, commands=not args.review_only)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
