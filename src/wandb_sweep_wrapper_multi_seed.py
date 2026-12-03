import sys
import os
import signal
import subprocess
import random
import time
import uuid
import json
import math
import wandb

from stage_gate_tuning_metric import BUDGET, METRIC as STAGE_GATE_METRIC, SCORING_VERSION, score_curve

# Track the currently running child so we can kill it on SIGTERM/SIGINT
_active_child = None


def _handle_signal(signum, frame):
    """Propagate termination signals to the active child subprocess."""
    if _active_child and _active_child.poll() is None:
        print(
            f"[sweep_wrapper] Received signal {signum}, killing child pid {_active_child.pid}"
        )
        try:
            os.killpg(os.getpgid(_active_child.pid), signal.SIGTERM)
        except OSError:
            _active_child.kill()
    wandb.finish(exit_code=1)
    sys.exit(1)


signal.signal(signal.SIGTERM, _handle_signal)
signal.signal(signal.SIGINT, _handle_signal)


def cli_to_sacred_args(argv):
    """Split sweep CLI args into Sacred options (--config, --env-config)
    and Sacred updates (everything else, passed after 'with').

    ``target_test_return`` is wrapper-only. It is used to derive a time-to-
    target sweep metric from each seed run's test-return history and must not
    be passed into the training config.
    """
    options = []
    updates = []
    target_test_return = None

    for arg in argv:
        if not arg.startswith("--"):
            continue
        key_value = arg[2:]
        key = key_value.split("=", 1)[0]
        if key == "target_test_return":
            if "=" not in key_value:
                raise ValueError(
                    "--target_test_return must be supplied as "
                    "--target_test_return=<number>."
                )
            target_test_return = float(key_value.split("=", 1)[1])
            if not math.isfinite(target_test_return):
                raise ValueError("--target_test_return must be finite.")
            continue
        if key in ["config", "env-config"]:
            options.append(arg)
        else:
            updates.append(key_value)


    return options, updates, target_test_return


def updates_to_config_dict(updates):
    """Convert Sacred-style update strings ('key=value') into a flat dict
    for passing as wandb config so sweep charts can display hyperparameters."""
    config = {}
    for u in updates:
        if "=" in u:
            k, v = u.split("=", 1)
            # Try to parse as Python literal (number, bool, etc.)
            try:
                v = json.loads(v)
            except (json.JSONDecodeError, ValueError):
                # Check common Python literals that aren't valid JSON
                if v == "True":
                    v = True
                elif v == "False":
                    v = False
        else:
            k, v = u, True
        config[k] = v
    return config


def stage_gate_runtime_defaults(options, updates):
    """Skip optional exact-gradient measurements in new Stage-Gate sweep trials.

    This affects neither evaluation nor learning; explicit diagnostic settings
    take precedence. It also applies to resumed legacy-metric sweep agents.
    """
    opts = dict(arg[2:].split("=", 1) for arg in options if "=" in arg)
    config = updates_to_config_dict(updates)
    stage_gate = (opts.get("env-config") == "stage_gate_mmdp"
                  and opts.get("config") in {"maa2c_stage_gate_mmdp",
                      "drmaa2c_gt_stage_gate_mmdp", "learnmaa2c_gt_stage_gate_mmdp"}
                  and config.get("env_args.key", "StageGateMMDP-v0") == "StageGateMMDP-v0")
    if stage_gate and "pg_diagnostics_enabled" not in config:
        print("[sweep_wrapper] Skipping optional policy-gradient diagnostics for tuning; "
              "evaluation, training budget and learning settings are unchanged.", flush=True)
        return [*updates, "pg_diagnostics_enabled=False"]
    return list(updates)


def run_seed(seed, script_path, options, updates, clean_env):
    """Run a single training seed as a subprocess with sweep env vars stripped.
    Returns (run_id, return_code)."""
    global _active_child
    run_id = uuid.uuid4().hex[:8]
    env = dict(clean_env)
    env["WANDB_RUN_ID"] = run_id  # so we can query this run later

    cmd = [
        sys.executable,
        script_path,
        *options,
        "with",
        *updates,
        f"seed={seed}",
    ]

    print(f"[sweep_wrapper] Starting seed={seed}, wandb_run_id={run_id}")
    # start_new_session=True puts child in its own process group so
    # os.killpg can cleanly kill it and any of its own children
    proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    _active_child = proc
    proc.wait()
    _active_child = None
    print(f"[sweep_wrapper] Seed={seed} finished with exit code {proc.returncode}")
    return run_id, proc.returncode


def fetch_run_metric(
    api, entity, project, run_id, metric_name, max_retries=6, delay=10
):
    """Fetch a metric from a finished run's summary via wandb API, with retries
    to handle propagation delay."""
    for attempt in range(max_retries):
        try:
            run = api.run(f"{entity}/{project}/{run_id}")
            if metric_name in run.summary:
                value = run.summary[metric_name]
                print(f"[sweep_wrapper]   run {run_id}: {metric_name}={value}")
                return value
            else:
                print(
                    f"[sweep_wrapper]   run {run_id}: metric '{metric_name}' not in summary yet (attempt {attempt+1}/{max_retries})"
                )
        except Exception as e:
            print(
                f"[sweep_wrapper]   run {run_id}: API error (attempt {attempt+1}/{max_retries}): {e}"
            )
        if attempt < max_retries - 1:
            time.sleep(delay)

    print(
        f"[sweep_wrapper]   WARNING: could not fetch '{metric_name}' for run {run_id} after {max_retries} attempts"
    )
    return None


def get_sweep_metric_name(api, entity, project, sweep_id):
    """Read the metric name from the sweep's config via wandb API."""
    try:
        sweep = api.sweep(f"{entity}/{project}/{sweep_id}")
        return sweep.config.get("metric", {}).get("name", None)
    except Exception as e:
        print(f"[sweep_wrapper] WARNING: could not read sweep metric config: {e}")
        return None


def fetch_steps_to_target(
    api, entity, project, run_id, target_test_return, t_max, max_retries=6, delay=10
):
    """Return the first in-budget environment step reaching the target.

    Test metrics are logged with the environment timestep as W&B's explicit
    step. A run that does not reach the target receives the right-censored
    value ``t_max + 1``.
    """
    for attempt in range(max_retries):
        try:
            run = api.run(f"{entity}/{project}/{run_id}")
            history_found = False
            target_seen = False
            for row in run.scan_history(keys=["test_return_mean", "_step"]):
                value = row.get("test_return_mean")
                step = row.get("_step")
                if value is None or step is None:
                    continue
                history_found = True
                if float(value) >= target_test_return:
                    target_seen = True
                if float(step) <= t_max and float(value) >= target_test_return:
                    print(
                        f"[sweep_wrapper]   run {run_id}: reached "
                        f"test_return_mean={value} at env step {step}"
                    )
                    return float(step)

            summary_value = run.summary.get("test_return_mean")
            if (summary_value is not None
                    and float(summary_value) >= target_test_return
                    and not target_seen):
                print(
                    f"[sweep_wrapper]   run {run_id}: history conflicts with "
                    "the run summary; retrying history scan "
                    f"(attempt {attempt + 1}/{max_retries})"
                )
                if attempt < max_retries - 1:
                    time.sleep(delay)
                continue

            if history_found:
                print(
                    f"[sweep_wrapper]   run {run_id}: target {target_test_return} "
                    f"not reached by t_max={t_max}; using {t_max + 1}"
                )
                return float(t_max + 1)
            print(
                f"[sweep_wrapper]   run {run_id}: test history is empty "
                f"(attempt {attempt + 1}/{max_retries})"
            )
        except Exception as e:
            print(
                f"[sweep_wrapper]   run {run_id}: history API error "
                f"(attempt {attempt + 1}/{max_retries}): {e}"
            )
        if attempt < max_retries - 1:
            time.sleep(delay)

    print(
        f"[sweep_wrapper]   ERROR: could not retrieve test history for "
        f"run {run_id} after {max_retries} attempts"
    )
    return None


def fetch_stage_gate_score(api, entity, project, run_id, max_retries=6, delay=10):
    """Score the complete unsampled evaluation history, retrying incomplete uploads."""
    for attempt in range(max_retries):
        try:
            run = api.run(f"{entity}/{project}/{run_id}")
            rows = ((row.get("_step"), row.get("test_return_mean"))
                    for row in run.scan_history(keys=["test_return_mean", "_step"]))
            value = score_curve(rows)
            print(f"[sweep_wrapper]   run {run_id}: {STAGE_GATE_METRIC}={value}")
            return value
        except Exception as exc:
            print(f"[sweep_wrapper]   run {run_id}: incomplete evaluation history: {exc} "
                  f"(attempt {attempt + 1}/{max_retries})")
            if attempt < max_retries - 1:
                time.sleep(delay)
    return None


def validate_stage_gate_scope(options, updates):
    """Do not apply the Stage-Gate metric to other environments or algorithms."""
    opts = dict(arg[2:].split("=", 1) for arg in options if "=" in arg)
    cfg = updates_to_config_dict(updates)
    return (opts.get("env-config") == "stage_gate_mmdp"
            and opts.get("config") in {"maa2c_stage_gate_mmdp", "learnmaa2c_gt_stage_gate_mmdp", "drmaa2c_gt_stage_gate_mmdp"}
            and cfg.get("env_args.key", "StageGateMMDP-v0") == "StageGateMMDP-v0"
            and cfg.get("t_max") == BUDGET)


if __name__ == "__main__":
    options, updates, target_test_return = cli_to_sacred_args(sys.argv[1:])
    updates = stage_gate_runtime_defaults(options, updates)
    script_path = "src/main.py"

    num_seeds = int(os.environ.get("SWEEP_NUM_SEEDS", "3"))
    seeds = [random.randint(0, 2**31 - 1) for _ in range(num_seeds)]

    # ── Immediately create the sweep-tracked run so the sweep agent's
    #    heartbeat stays alive during long seed training runs.
    #    This is safe: child subprocesses are separate OS processes and
    #    their own wandb.init() calls don't conflict with this one. ──
    hparam_config = updates_to_config_dict(updates)
    if target_test_return is not None:
        hparam_config["target_test_return"] = target_test_return
    hparam_config["num_seeds"] = num_seeds
    hparam_config["seeds"] = seeds

    hparam_tag = uuid.uuid4().hex[:6]
    run_name = f"sweep_{hparam_tag}"

    sweep_run = wandb.init(
        config=hparam_config,
        name=f"{run_name}-sweep",
        tags=["sweep_summary"],
    )
    entity = sweep_run.entity
    project = sweep_run.project
    sweep_id = os.environ.get("WANDB_SWEEP_ID", "")

    print(f"[sweep_wrapper] Sweep run created: {sweep_run.id} (name={run_name}-sweep)")

    # ── Build a clean env: strip sweep-specific vars so each subprocess
    #    creates an independent wandb run (not the sweep-tracked one) ──
    sweep_env_keys = [
        "WANDB_SWEEP_ID",
        "WANDB_SWEEP_PARAM_PATH",
        "WANDB_AGENT_ID",
        "WANDB_RUN_ID",
    ]
    clean_env = {k: v for k, v in os.environ.items() if k not in sweep_env_keys}
    clean_env["WANDB_NAME"] = run_name  # shared name for all seed runs

    # ── Run all seeds as subprocesses ──
    print(f"[sweep_wrapper] Running {num_seeds} seeds: {seeds} (name={run_name})")
    run_ids = []
    for seed in seeds:
        run_id, rc = run_seed(seed, script_path, options, updates, clean_env)
        if rc != 0:
            print(f"[sweep_wrapper] ABORTING: seed {seed} failed with exit code {rc}")
            wandb.finish(exit_code=rc)
            sys.exit(rc)
        run_ids.append(run_id)

    # ── Compute averaged metric and report to the sweep run ──
    api = wandb.Api()

    metric_name = get_sweep_metric_name(api, entity, project, sweep_id)
    if not metric_name:
        metric_name = os.environ.get("SWEEP_METRIC_NAME", "test_return_mean")
        print(f"[sweep_wrapper] Using fallback metric name: {metric_name}")
    else:
        print(f"[sweep_wrapper] Sweep metric: {metric_name}")

    stage_gate_mode = metric_name == STAGE_GATE_METRIC
    if stage_gate_mode and not validate_stage_gate_scope(options, updates):
        print("[sweep_wrapper] ERROR: Stage-Gate scoring requires the StageGateMMDP-v0 MAA2C, DrMAA2C or LearnMAA2C config and t_max=1500000")
        wandb.finish(exit_code=1)
        sys.exit(1)
    time_to_target_mode = metric_name == "steps_to_target"
    if target_test_return is not None and not time_to_target_mode:
        print(
            "[sweep_wrapper] ERROR: --target_test_return was supplied, but "
            f"the sweep metric is {metric_name!r}; use steps_to_target or "
            "remove the target argument"
        )
        wandb.finish(exit_code=1)
        sys.exit(1)
    if time_to_target_mode and target_test_return is None:
        print(
            "[sweep_wrapper] ERROR: a steps_to_target sweep requires "
            "--target_test_return=<number>"
        )
        wandb.finish(exit_code=1)
        sys.exit(1)

    if time_to_target_mode:
        try:
            t_max = float(updates_to_config_dict(updates)["t_max"])
        except (KeyError, TypeError, ValueError):
            print(
                "[sweep_wrapper] ERROR: a steps_to_target sweep requires "
                "an explicit numeric t_max"
            )
            wandb.finish(exit_code=1)
            sys.exit(1)

    print(f"[sweep_wrapper] Fetching metrics from {len(run_ids)} seed runs...")
    values = []
    for run_id in run_ids:
        if stage_gate_mode:
            val = fetch_stage_gate_score(api, entity, project, run_id)
        elif time_to_target_mode:
            val = fetch_steps_to_target(
                api, entity, project, run_id, target_test_return, t_max
            )
        else:
            val = fetch_run_metric(api, entity, project, run_id, metric_name)
        if val is not None:
            values.append(float(val))

    if len(values) != len(run_ids):
        print(
            f"[sweep_wrapper] ERROR: retrieved {len(values)} of "
            f"{len(run_ids)} seed metrics for {metric_name}; refusing to "
            "average an incomplete seed set"
        )
        wandb.finish(exit_code=1)
        sys.exit(1)

    if not values:
        print("[sweep_wrapper] ERROR: no metric values retrieved from any seed run")
        wandb.finish(exit_code=1)
        sys.exit(1)

    avg_value = sum(values) / len(values)
    print(
        f"[sweep_wrapper] Average {metric_name} across {len(values)} seeds: {avg_value}"
    )

    # Log averaged metric + per-seed breakdown to the sweep run
    log_data = {metric_name: avg_value}
    if stage_gate_mode:
        log_data["stage_gate_scoring_version"] = SCORING_VERSION
    for i, (seed, val) in enumerate(zip(seeds, values)):
        log_data[f"{metric_name}_seed{i}"] = val
        log_data[f"seed_{i}"] = seed
    wandb.log(log_data)

    # Store seed run IDs in config for traceability
    wandb.config.update({"seed_run_ids": run_ids})

    wandb.finish()
    print(
        f"[sweep_wrapper] Done. Sweep summary run logged with {metric_name}={avg_value}"
    )
