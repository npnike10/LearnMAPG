"""One externally sampled seed pair per Optuna trial. No resampling or automatic retries."""

from collections.abc import Callable
from contextlib import contextmanager
import json
import math
from pathlib import Path
import re

import optuna
from optuna.trial import TrialState


def _postgres_url(storage_url):
    if not storage_url or not storage_url.startswith(("postgresql://", "postgresql+psycopg://")):
        raise ValueError("Set TUNING_STORAGE_URL to the shared PostgreSQL URL")
    return storage_url.replace("postgresql+psycopg://", "postgresql://", 1)


def check_postgres(storage_url):
    """Check login and server mode without initializing Optuna or taking study locks."""
    import psycopg

    url = _postgres_url(storage_url)
    try:
        with psycopg.connect(url, connect_timeout=5) as connection:
            read_only, = connection.execute(
                "SELECT current_setting('transaction_read_only')::boolean"
            ).fetchone()
    except Exception:
        # Driver errors and malformed connection strings can contain credentials.
        raise ValueError("PostgreSQL check failed. Check TUNING_STORAGE_URL and connectivity.") from None
    if read_only:
        raise ValueError("TUNING_STORAGE_URL points to a read-only PostgreSQL session")


@contextmanager
def _registration(study_name, storage_url, journal_dir, *, read_only=False):
    """Serialize schema setup, protocol check and parent ID reservation only."""
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", study_name):
        raise ValueError("Invalid study name")
    if storage_url is None:
        import fcntl

        journal = Path(journal_dir) / f"{study_name}.log"
        if read_only and not journal.is_file():
            raise KeyError(f"No journal for {study_name}")
        journal.parent.mkdir(parents=True, exist_ok=True)
        with journal.open("ab") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            backend = optuna.storages.journal.JournalFileBackend(str(journal))
            yield optuna.storages.JournalStorage(backend)
        return

    url = _postgres_url(storage_url)
    import psycopg
    from sqlalchemy.pool import NullPool

    with psycopg.connect(url) as connection:
        # Optuna can race to initialize the same empty database on the first launch.
        connection.execute("SELECT pg_advisory_xact_lock(hashtext('epymarl_tuning'))")
        yield optuna.storages.RDBStorage(
            url.replace("postgresql://", "postgresql+psycopg://", 1),
            engine_kwargs={"poolclass": NullPool},
            skip_table_creation=read_only,
        )


def _study(storage, name, protocol_id=None):
    # The pruner is a worker setting. Optuna does not store it with the study.
    pruner = optuna.pruners.HyperbandPruner(min_resource=1, max_resource=4, reduction_factor=2)
    if protocol_id is None:
        return optuna.load_study(study_name=name, storage=storage, pruner=pruner)
    study = optuna.create_study(study_name=name, storage=storage, direction="maximize",
                                pruner=pruner, load_if_exists=True)
    if study.directions != [optuna.study.StudyDirection.MAXIMIZE]:
        raise ValueError("Study must maximize AUC")
    if "protocol_id" not in study.user_attrs and not study.trials:
        study.set_user_attr("protocol_id", protocol_id)
    if study.user_attrs.get("protocol_id") != protocol_id:
        raise ValueError("Study protocol mismatch")
    return study


def _summary(trial):
    return {
        "trial_number": trial.number,
        "state": trial.state.name,
        # Optuna assigns pruned trials their last intermediate value.
        "final_auc": trial.value if trial.state == TrialState.COMPLETE else None,
        "protocol_id": trial.user_attrs.get("protocol_id"),
        "metadata": trial.user_attrs.get("metadata", {}),
        "decisions": trial.user_attrs.get("decisions", []),
        "result_data": trial.user_attrs.get("result_data"),
    }


def read_study(*, study_name: str, storage_url: str | None = None,
               journal_dir: Path = Path("results/tuning")) -> list[dict]:
    """Return trial records including incomplete and failed attempts."""
    with _registration(study_name, storage_url, journal_dir, read_only=True) as storage:
        return [_summary(trial) for trial in _study(storage, study_name).trials]


def _auc(value):
    if isinstance(value, bool) or value is None or not math.isfinite(value):
        raise ValueError("Expected a finite mean AUC")
    return float(value)


def run_trial(*, study_name: str, protocol_id: str, metadata: dict,
              objective: Callable, storage_url: str | None = None,
              journal_dir: Path = Path("results/tuning"), max_trials: int | None = None,
              result_data: dict | None = None) -> dict:
    """Run one seed pair. The objective fills result_data and returns None only on prune."""
    if not isinstance(protocol_id, str) or not protocol_id.strip():
        raise ValueError("Missing protocol_id")
    if max_trials is not None and (type(max_trials) is not int or max_trials < 1):
        raise ValueError("max_trials must be a positive integer")
    if result_data is not None and not isinstance(result_data, dict):
        raise TypeError("result_data must be a dictionary")
    parent = metadata.get("parent_run_id")
    if not isinstance(parent, str) or not parent.strip() or not isinstance(metadata.get("params"), dict):
        raise ValueError("Trial metadata requires parent_run_id and params")
    json.dumps(metadata, allow_nan=False)

    decisions = []

    def decide(step: int, mean_auc: float) -> bool:
        if decisions and not decisions[-1]["continue"]:
            raise ValueError("Already pruned")
        if type(step) is not int or step not in (1, 2) or step != len(decisions) + 1:
            raise ValueError("Expected pruning steps 1 then 2, once each")
        score = _auc(mean_auc)
        trial.report(score, step)
        proceed = not trial.should_prune()
        decisions.append({"step": step, "mean_auc": score, "continue": proceed})
        trial.set_user_attr("decisions", decisions.copy())
        return proceed

    trial = None
    try:
        with _registration(study_name, storage_url, journal_dir) as storage:
            study = _study(storage, study_name, protocol_id)
            trials = study.trials
            if any(t.user_attrs.get("metadata", {}).get("parent_run_id") == parent
                   for t in trials):
                raise ValueError("Duplicate parent_run_id in study")
            # Running and failed attempts also occupy a slot. Never silently resample.
            if max_trials is not None and len(trials) >= max_trials:
                raise ValueError(f"Study trial cap reached ({max_trials})")
            trial = study.ask()
            trial.set_user_attr("protocol_id", protocol_id)
            trial.set_user_attr("metadata", metadata)

        result = objective(decide)
        if decisions and not decisions[-1]["continue"]:
            if result is not None:
                raise ValueError("Pruned trial must return None")
            state = TrialState.PRUNED
        else:
            if len(decisions) != 2:
                raise ValueError("Trial ended before both pruning steps")
            result = _auc(result)
            state = TrialState.COMPLETE
        if result_data is not None:
            # Store a single immutable snapshot of both seed curves and their scores.
            trial.set_user_attr("result_data", json.loads(json.dumps(result_data, allow_nan=False)))
    except BaseException:
        if trial is not None:
            study.tell(trial, state=TrialState.FAIL)
        raise

    # At the maximum horizon, finalize directly. No pruning decision at step 4.
    return _summary(study.tell(trial, result, state=state))
