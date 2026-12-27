"""Read-only preflight for the user's explicit tmux start, inside the pinned venv."""

import os
import sys

from .config import PROJECT, canonical, load
from .verify import verify


def check(sweep, spec):
    verify(spec)
    remote = sweep.config
    if "early_terminate" in remote or canonical({k: remote.get(k) for k in spec}) != canonical(spec):
        raise ValueError("This W&B sweep ID is for a different reviewed configuration")
    if str(sweep.state).upper() in {"FINISHED", "CANCELED", "CANCELLED", "CRASHED", "PAUSED"}:
        raise ValueError(f"W&B reports {sweep.state}. Review the sweep before starting agents.")


def main():
    import wandb

    path = f"{os.environ['WANDB_ENTITY']}/{PROJECT}/{sys.argv[1]}"
    check(wandb.Api().sweep(path), load(os.environ["CFG"]))


if __name__ == "__main__":
    main()
