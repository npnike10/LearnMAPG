"""W&B agent entry point. The user creates the sweep and launches the agent."""

import os
from pathlib import Path
import signal
import socket
import sys
import uuid

import optuna

from .best import save_best, select_winner
from .config import METRIC, PROJECT, ROOT, RUNG_INDICES, check_sample, constants, revision, training_command
from .pair import run_pair
from .scoring import score_pair
from .storage import read_study, run_trial
from .verify import profiles


def study_options(sweep_id, values):
    if not sweep_id or not sweep_id.isalnum():
        raise ValueError("Expected the W&B sweep ID alone")
    url = None
    if values["tune_backend"] == "postgresql":
        url = os.environ.get("TUNING_STORAGE_URL")
        if not url:
            raise ValueError("Distributed mode requires TUNING_STORAGE_URL on every worker")
    journal_dir = Path(os.environ.get("TUNING_JOURNAL_DIR", ROOT / "results/tuning"))
    return dict(study_name="epymarl-" + sweep_id, storage_url=url, journal_dir=journal_dir)


def child_environment(parent, run_id, seed):
    # A child must never claim a second sweep slot, reuse its parent's session,
    # inherit a stale run ID, or receive database credentials.
    remove = {"WANDB_SERVICE", "WANDB__SERVICE", "_WANDB_SERVICE", "WANDB_SWEEP_ID",
              "WANDB_SWEEP_PARAM_PATH", "WANDB_AGENT_ID", "WANDB_CONFIG_PATHS",
              "WANDB_RESUME", "WANDB_RUN_GROUP", "WANDB_JOB_TYPE", "TUNING_STORAGE_URL"}
    env = {k: v for k, v in os.environ.items() if k not in remove}
    env.update(WANDB_PROJECT=PROJECT, WANDB_ENTITY=parent.entity, WANDB_RUN_ID=run_id,
               WANDB_NAME=f"{parent.id}-seed-{seed}", WANDB_JOB_TYPE="tuning-seed",
               EPYMARL_EVAL_INTERVALS="40", MAPG_USE_WANDB="true")
    return env


def execute(parent):
    values = dict(parent.config)
    spec = check_sample(values)
    # Restore reviewed scalar types for Sacred and the trial record after validation.
    values.update(constants(spec))
    if parent.project != PROJECT or not parent.entity:
        raise ValueError(f"Require a W&B entity and project {PROJECT}")
    machine = os.environ.get("TUNING_MACHINE")
    if machine not in profiles(values):
        raise ValueError("TUNING_MACHINE must match a machine in the reviewed sweep")
    storage = study_options(parent.sweep_id, values)
    seeds = [values["tune_seed_a"], values["tune_seed_b"]]
    ids = [uuid.uuid4().hex[:16] for _ in seeds]
    commands = [training_command(sys.executable, values, seed) for seed in seeds]
    environments = [child_environment(parent, uid, seed) for uid, seed in zip(ids, seeds)]
    rev = revision()
    if os.getenv("TUNING_WORKSPACE"):
        expected = (os.environ["TUNING_SWEEP_ID"], os.environ["TUNING_PROTOCOL"],
                    os.environ["TUNING_REVISION"], os.environ["TUNING_ENTITY"])
        if (parent.sweep_id, values["tune_id"], rev, parent.entity) != expected:
            raise ValueError("W&B assignment differs from the reviewed workspace")
    metadata = dict(parent_run_id=parent.id, seed_run_ids=ids, params=values, revision=rev,
                    machine=machine, host=socket.gethostname(), optuna_version=optuna.__version__)
    parent.summary.update({"seed_run_ids": ids, "seeds": seeds, "revision": rev,
                           "study": storage["study_name"], "machine": machine})
    curves = [[], []]
    scores = []

    def objective(decide):
        def on_pair(left, right):
            index = left["index"]
            if index != right["index"] or index != len(curves[0]):
                raise ValueError("Mismatched seed evaluations")
            curves[0].append(left)
            curves[1].append(right)
            if index not in RUNG_INDICES:
                return True
            score = score_pair(curves, values["t_max"], index)
            scores.append(score)
            keep = index == 20 or decide(index // 5, score["mean_auc"])
            # The selection metric is published only after two clean child exits.
            parent.log({**score, "evaluation_index": index, "promoted": keep}, step=index)
            return keep

        completed = run_pair(commands, environments, on_pair=on_pair,
                             timeout=float(os.getenv("TUNING_IDLE_SECONDS", "14400")))
        if completed:
            return scores[-1]["mean_auc"]
        return None

    # Include revision and Optuna version so a restart cannot silently change the algorithm.
    protocol_id = f"{values['tune_id']}-{rev}-{optuna.__version__}"
    if values["tune_backend"] == "journal":
        protocol_id += "-" + metadata["host"]
    result = run_trial(**storage, protocol_id=protocol_id, metadata=metadata, objective=objective,
                       max_trials=values["tune_count"], result_data={"curves": curves, "scores": scores})
    parent.summary.update({"trial_number": result["trial_number"], "trial_state": result["state"],
                           "training_steps": sum(scores[-1]["actual_steps"]),
                           "decisions": result["decisions"]})
    if result["state"] == "COMPLETE":
        parent.log({METRIC: result["final_auc"], "final_mean_return": scores[-1]["mean_return"]})
    # The last agent can finish with a prune. Never fail an already recorded
    # trial because its optional local summary could not be written.
    try:
        winner = select_winner(spec, read_study(**storage))
        if winner is not None:
            save_best(ROOT, spec, parent.sweep_id, winner["metadata"])
    except Exception as exc:
        print(f"Warning: could not update best_params.json for {parent.sweep_id}: {exc}",
              file=sys.stderr)
    return result


def _terminate(signum, frame):
    raise InterruptedError(f"Received signal {signum}")


def main():
    if Path.cwd() != ROOT or not os.getenv("WANDB_SWEEP_ID"):
        raise SystemExit("Run through a W&B agent from the repository root")
    if os.environ.get("WANDB_PROJECT", PROJECT) != PROJECT:
        raise SystemExit("Check the project selected by the agent")
    signal.signal(signal.SIGTERM, _terminate)
    import wandb

    with wandb.init(job_type="tuning", tags=["sweep_summary"]) as parent:
        # Let W&B record process failures. Only Optuna can certify trial state,
        # since final logging can fail after the stored trial has completed.
        execute(parent)


if __name__ == "__main__":
    main()
