"""Index the tuned values of completed studies using their stored Optuna scores."""

import fcntl
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config import constants, load
from .verify import compare


def select_winner(spec, trials):
    """Wait for every slot, including a last trial that was pruned."""
    complete = [t for t in trials if t["state"] == "COMPLETE"]
    if (len(trials) != spec["run_cap"] or not complete
            or any(t["state"] not in ("COMPLETE", "PRUNED") for t in trials)):
        return None
    if len({t["protocol_id"] for t in trials}) != 1:
        raise ValueError("Mixed protocols")
    if len({t["metadata"]["parent_run_id"] for t in trials}) != len(trials):
        raise ValueError("Repeated parent")
    fixed = constants(spec)
    for trial in trials:
        params = trial["metadata"]["params"]
        if any(params[k] != v for k, v in fixed.items()):
            raise ValueError("Mismatched sweep")
    for trial in complete:
        score = trial["result_data"]["scores"][-1]
        if (score["cutoff"] != fixed["t_max"] // 2
                or score["mean_auc"] != trial["final_auc"]):
            raise ValueError("Inconsistent final score")
    return max(complete, key=lambda t: (t["final_auc"], -t["trial_number"]))


def save_best(root, spec, sweep_id, winner, *, replace=False):
    """Index the first winner. Only an explicit audited retune can replace it."""
    path = Path(os.environ.get("TUNING_BEST_PARAMS", root / "results/tuning/best_params.json"))
    params = winner["params"]
    algorithm, family = params["tune_algorithm"], params["tune_family"]
    # A shorter check can finish before production. Compare the scientific
    # settings with the pinned preset, allowing different hosts and storage.
    reference = root / "tuning/sweeps" / f"{algorithm}_{family}.yaml"
    if not replace and reference.is_file():
        try:
            compare(constants(load(reference)), constants(spec))
        except ValueError as exc:
            print(f"Skipped indexing {sweep_id} in {path}. {exc} vs {reference.name}.")
            return
    entry = {"sweep_id": sweep_id, "run_id": winner["parent_run_id"]}
    entry.update({k: params[k] for k, setting in spec["parameters"].items() if "value" not in setting})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        index = json.loads(path.read_text()) if path.exists() else {}
        families = index.setdefault(algorithm, {})
        if not replace and family in families:
            current = families[family]["sweep_id"]
            if current != sweep_id:
                print(f"Kept {current} for {algorithm}/{family} in {path}. "
                      f"Use tuning.report with --replace-best to select {sweep_id}.")
            return
        families[family] = entry
        payload = json.dumps(index, indent=2, sort_keys=True, allow_nan=False) + "\n"
        tmp = NamedTemporaryFile("w", dir=path.parent, delete=False)
        try:
            with tmp:
                tmp.write(payload)
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    print(f"Best parameters for {algorithm}/{family} saved to {path}")
