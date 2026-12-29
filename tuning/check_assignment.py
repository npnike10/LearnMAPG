"""Read-only preflight before any W&B agent can request a sweep slot."""

import os
import sys

from .config import PROJECT, canonical, load, matches_fixed
from .verify import verify


def check_storage():
    from .storage import check_postgres

    check_postgres(os.getenv("TUNING_STORAGE_URL"))


def check(sweep, spec):
    values, _ = verify(spec)
    remote = sweep.config
    mismatch = "This W&B sweep ID is for a different reviewed configuration"
    if "early_terminate" in remote:
        raise ValueError(f"{mismatch}: early_terminate")
    for key, expected in spec.items():
        if key != "parameters" and canonical(remote.get(key)) != canonical(expected):
            raise ValueError(f"{mismatch}: {key}")
    params = remote.get("parameters")
    if not isinstance(params, dict) or params.keys() != spec["parameters"].keys():
        raise ValueError(f"{mismatch}: parameter names")
    for key, expected in spec["parameters"].items():
        actual = params[key]
        if "value" in expected and isinstance(actual, dict) and set(actual) == {"value"}:
            valid = matches_fixed(actual["value"], expected["value"])
        else:
            valid = canonical(actual) == canonical(expected)
        if not valid:
            raise ValueError(f"{mismatch}: parameters.{key}")
    if str(sweep.state).upper() in {"FINISHED", "CANCELED", "CANCELLED", "CRASHED", "PAUSED"}:
        raise ValueError(f"W&B reports {sweep.state}. Review the sweep before starting agents.")
    if values["tune_backend"] == "postgresql":
        check_storage()


def main():
    if sys.argv[1:] == ["--storage-only"]:
        return check_storage()
    if len(sys.argv) != 2 or not sys.argv[1].isalnum():
        raise ValueError("Pass a short W&B sweep ID or --storage-only")
    import wandb

    path = f"{os.environ['WANDB_ENTITY']}/{PROJECT}/{sys.argv[1]}"
    check(wandb.Api().sweep(path), load(os.environ["CFG"]))


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
