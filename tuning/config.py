"""One source of truth for review, validation and the parameters delivered to Sacred."""

import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

import yaml


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRAIN = ROOT / "src/config"
PROJECT = "Marginal-Rewards"
METRIC = "final_mean_auc"
RUNG_INDICES = (5, 10, 20)
# Never use these POGEMA instances for tuning or periodic evaluation.
POGEMA_HOLDOUT = range(2_000_000, 2_001_000)


def load(path):
    with Path(path).open() as f:
        return yaml.safe_load(f)


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _file(directory, name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError(f"Invalid preset name {name!r}")
    return load(directory / (name + ".yaml"))


def _flat(mapping, prefix=""):
    for key, value in mapping.items():
        if isinstance(value, dict):
            yield from _flat(value, prefix + key + ".")
        else:
            yield prefix + key, value


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def check_seeds(seeds, final_seeds=()):
    if len(seeds) != 2:
        raise ValueError("Exactly two training seeds required")
    # Reserve the full block even on native VMAS, for consistency with subprocess runs.
    ids = [*seeds, *final_seeds]
    if any(type(s) is not int or not 0 <= s <= 2**32 - 10 for s in ids):
        raise ValueError("Invalid seed or derived environment seed")
    ids.sort()
    if any(b - a < 10 for a, b in zip(ids, ids[1:])):
        raise ValueError("Overlapping seed blocks (base seed through base seed + 9)")


def _validate_space(key, dist):
    if set(dist) == {"values"}:
        values = dist["values"]
        if (not isinstance(values, list) or len(values) < 2
                or any(type(v) not in (int, float, bool, str) for v in values)
                or len({canonical(v) for v in values}) != len(values)):
            raise ValueError(f"Invalid categorical choices for {key}")
    elif (set(dist) == {"min", "max", "distribution"}
          and dist["distribution"] in ("uniform", "log_uniform_values")):
        lo, hi = dist["min"], dist["max"]
        if (not all(type(v) in (int, float) and math.isfinite(v) for v in (lo, hi))
                or lo >= hi or (dist["distribution"] == "log_uniform_values" and lo <= 0)):
            raise ValueError(f"Invalid range for {key}")
    else:
        raise ValueError(f"Unsupported distribution for {key}")


def build(algorithm, family, horizon, seeds, *, count=None, machine=None):
    """Return the standalone sweep plus resolved training defaults for comparison."""
    protocol = load(HERE / "protocol.yaml")
    algo = _file(HERE / "algorithms", algorithm)
    env = _file(HERE / "environments", family)
    if family not in algo["families"] or not algo["schedules"].strip():
        raise ValueError("Missing algorithm/family preset or schedule review")
    preset = algo["families"][family]
    if machine is not None and machine not in load(HERE / "machines.yaml"):
        raise ValueError(f"Unknown machine {machine!r}")
    if count is None:
        count = protocol["configurations"]
    if type(count) is not int or count not in (10, 15):
        raise ValueError("Expected a predeclared budget of 10 or 15")
    if type(horizon) is not int or horizon <= 0 or horizon % 40:
        raise ValueError("Reference horizon must be positive and divisible by 40")
    check_seeds(seeds)
    if (protocol["project"] != PROJECT or protocol["intervals"] != 40 or protocol["episodes"] != 100
            or protocol["hyperband"] != dict(min_resource=1, max_resource=4,
                                             reduction_factor=2, steps_per_unit_fraction=0.125)):
        raise ValueError("Protocol differs from the supported Hyperband/evaluation schedule")
    base = {}
    for data in (load(TRAIN / "default.yaml"), _file(TRAIN / "envs", env["env-config"]),
                 _file(TRAIN / "algs", preset["config"])):
        base.update(_flat(data))
    search = {**algo["search"], **preset.get("search", {})}
    fixed = {**env["fixed"], **algo["fixed"], **preset.get("fixed", {})}
    required = {**protocol["fixed"], "t_max": horizon, "test_interval": horizon // 40,
                "test_nepisode": protocol["episodes"], "wandb_project": PROJECT}
    conflicts = (fixed.keys() & search.keys()) | (required.keys() & (fixed.keys() | search.keys()))
    if conflicts:
        raise ValueError(f"Repeated fixed or tuned keys: {sorted(conflicts)}")
    fixed.update(required)
    if not search:
        raise ValueError("Empty search space")
    for key in fixed.keys() | search.keys():
        if key.startswith("tune_") or key in ("seed", "env_args.seed", "wandb_team"):
            raise ValueError(f"Reserved key {key}")
        if key not in base and not key.startswith("env_args."):
            raise ValueError(f"Unknown EPyMARL parameter {key}")
    for key, dist in search.items():
        _validate_space(key, dist)
    effective = {**base, **fixed}
    task = effective.get("env_args.key") or effective.get("env_args.map_name")
    smax = effective["env"] == "smax"
    if smax or effective["parallel_backend"] == "smax":
        if not (smax and effective["parallel_backend"] == "smax"):
            raise ValueError("Use env=smax with parallel_backend=smax")
        # The simulator owns the battle deadline and the scenario controls both rosters.
        overrides = {k for k in fixed.keys() | search.keys()
                     if k == "env_args" or k.startswith("env_args.")}
        if overrides != {"env_args.map_name"} or "env_args.map_name" not in fixed:
            raise ValueError("SMAX requires a fixed env_args.map_name and no other env_args overrides")
        if "test_seed" in effective or "test_seed" in search:
            raise ValueError("SMAX uses advancing battles without a fixed test_seed")
    limit = effective.get("env_args.max_steps" if smax else "env_args.time_limit")
    if not task or type(limit) is not int or limit <= 0:
        raise ValueError("Set a representative task and a positive episode time limit")
    if effective["parallel_backend"] not in ("subprocess", "vmas", "jumanji", "smax"):
        raise ValueError("Unknown parallel backend")
    for key, expected in dict(test_initial=True, test_final=True, batch_size_run=10,
                              common_reward=True, reward_scalarisation="sum", test_greedy=True,
                              truncation_as_termination=False,
                              add_value_last_step=True, save_model=False, use_wandb=True,
                              wandb_mode="online", runner="parallel", checkpoint_path="",
                              evaluate=False, save_replay=False).items():
        if canonical(effective.get(key)) != canonical(expected) or key in search:
            raise ValueError(f"Invalid protocol setting: {key}")
    if effective["test_interval"] < effective["batch_size_run"] * limit:
        raise ValueError("A rollout could skip an evaluation grid point")
    ppo_learners = {"mappo": "ppo_learner", "drmappo": "drmappo_learner", "dae_mappo": "dae_mappo"}
    if algorithm in ppo_learners:
        if effective["learner"] != ppo_learners[algorithm] or "learner" in search or any(
                effective[k] != 10 or k in search for k in ("batch_size", "buffer_size")):
            raise ValueError(f"Expected {algorithm.upper()} updates from each 10-episode rollout")
    if algorithm == "dae_mappo":
        for key, expected in dict(mac="recorded_mappo_mac", action_selector="soft_policies",
                                  mask_before_softmax=True, agent_output_type="pi_logits").items():
            if canonical(effective.get(key)) != canonical(expected) or key in search:
                raise ValueError(f"DAE-MAPPO requires recorded masked action probabilities: {key}")
        if any(effective.get(k) or k in search for k in (
                "ground_truth_reward_oracle", "gt_reward", "use_lbf_ground_truth_reward")):
            raise ValueError("Learned DAE-MAPPO cannot use a reward oracle")
    if effective["parallel_backend"] == "vmas" and not (
            effective["env"] == "gymma" and task.startswith("vmas-")):
        raise ValueError("Native VMAS requires a vmas- task in Gymma")
    cleaner = effective["env"] == "jumanji"
    if cleaner or effective["parallel_backend"] == "jumanji":
        if not (cleaner and effective["parallel_backend"] == "jumanji" and task == "Cleaner-v0"):
            raise ValueError("Cleaner-v0 requires env=jumanji and parallel_backend=jumanji")
        if "test_seed" in effective or "test_seed" in search:
            raise ValueError("Cleaner uses fresh evaluation mazes without a fixed test_seed")
    metadata = dict(config=preset["config"], tune_algorithm=algorithm, tune_family=family,
                    tune_seed_a=seeds[0], tune_seed_b=seeds[1], tune_count=count,
                    tune_backend="journal" if machine else "postgresql",
                    tune_machine=machine or "distributed", tune_intervals=40,
                    tune_min_fraction=0.125, tune_max_fraction=0.5, tune_reduction_factor=2)
    metadata["env-config"] = env["env-config"]
    lifelong = base["env"] == "pogema" and base.get("env_args.map_generator") == "toolbox_random"
    if (lifelong or cleaner) and any(
            k == "env_args" or k.startswith("env_args.") for k in fixed.keys() | search.keys()):
        raise ValueError("Use the shared environment preset without env_args overrides")
    if lifelong and "test_seed" not in base:
        raise ValueError("The shared POGEMA preset must define the final test_seed")
    if "test_seed" in base:
        # Fixed scenario blocks use the tuning override and the final task default.
        tuning_start, final_start = fixed.get("test_seed"), base["test_seed"]
        n = fixed["test_nepisode"]
        if any(type(s) is not int or not 0 <= s <= 2**30 - n for s in (tuning_start, final_start)):
            raise ValueError("Both evaluation seed blocks must be fixed and below 2**30")
        if abs(tuning_start - final_start) < n:
            raise ValueError("Overlapping tuning and final evaluation seed blocks")
        metadata["tune_final_test_seed"] = final_start
        if lifelong:
            if any(s < POGEMA_HOLDOUT.stop and s + n > POGEMA_HOLDOUT.start
                   for s in (tuning_start, final_start)):
                raise ValueError("Evaluation seed blocks overlap the reserved POGEMA holdout")
            metadata["tune_holdout_test_seed"] = POGEMA_HOLDOUT.start
            metadata["tune_holdout_episodes"] = len(POGEMA_HOLDOUT)
    params = {k: {"value": v} for k, v in {**metadata, **fixed}.items()}
    params.update(search)
    spec = dict(name=f"{algorithm}_{family}", project=PROJECT, program="tuning/wrapper.py",
                command=["${env}", "${interpreter}", "-m", "tuning.wrapper"],
                method="random", metric=dict(name=METRIC, goal="maximize"),
                run_cap=count, parameters=params)
    identity = canonical([spec, base, protocol, algo["schedules"]])
    params["tune_id"] = {"value": hashlib.sha256(identity.encode()).hexdigest()}
    return spec, base


def rebuild(values):
    args = (values["tune_algorithm"], values["tune_family"], values["t_max"],
            [values["tune_seed_a"], values["tune_seed_b"]])
    machine = None if values["tune_machine"] == "distributed" else values["tune_machine"]
    return build(*args, count=values["tune_count"], machine=machine)


def constants(spec):
    return {k: v["value"] for k, v in spec["parameters"].items() if "value" in v}


def matches_fixed(value, expected):
    """W&B can return a reviewed integral float such as 1.0 as the integer 1."""
    if type(expected) is float and type(value) is int:
        return value == expected
    return canonical(value) == canonical(expected)


def check_sample(values):
    spec, _ = rebuild(values)
    if set(values) != set(spec["parameters"]):
        raise ValueError("Sample has missing or unexpected keys")
    for key, dist in spec["parameters"].items():
        value = values[key]
        if "value" in dist:
            valid = matches_fixed(value, dist["value"])
        elif "values" in dist:
            valid = canonical(value) in {canonical(v) for v in dist["values"]}
        else:
            valid = type(value) in (int, float) and dist["min"] <= value <= dist["max"]
        if not valid:
            raise ValueError(f"Sample differs from the reviewed protocol: {key}")
    return spec


def train_settings(values):
    return {k: v for k, v in values.items()
            if not k.startswith("tune_") and k not in ("config", "env-config")}


def training_command(python, values, seed):
    args = [python, "src/main.py", "--config=" + values["config"],
            "--env-config=" + values["env-config"], "with"]
    for key, value in train_settings(values).items():
        # main.py reads the environment key before Sacred parses the arguments.
        literal = value if key in ("env_args.key", "env_args.map_name") else repr(value)
        args.append(f"{key}={literal}")
    return [*args, f"seed={seed}"]
