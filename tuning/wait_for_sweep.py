"""Wait for one verified local sweep, then start one explicitly assigned successor."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import fcntl
import re
import socket
import subprocess
import time

from . import machine_status, workspace, worktrees
from .config import ROOT, constants, load
from .verify import compare


def validate(previous, target):
    """Check the two pinned workspaces before arming and again at handover."""
    if not (previous.ready and previous.started and re.fullmatch(r"[a-zA-Z0-9]+", previous.sweep_id)):
        raise ValueError("Predecessor must be a started sweep or a verified archive")
    if not target.ready or target.removed or target.sweep_id or target.started:
        raise ValueError("Target must be ready and unassigned")
    if previous.host != socket.gethostname() or not previous.entity or not previous.devices:
        raise ValueError("Expected a local workspace with an entity and allocated devices")
    for key in ("host", "machine", "entity", "devices", "threads"):
        if getattr(previous, key) != getattr(target, key):
            raise ValueError(f"Workspace mismatch on {key}")
    first, second = (constants(load(w.config)) for w in (previous, target))
    for values in (first, second):
        if values["tune_backend"] != "journal" or values["tune_machine"] != previous.machine:
            raise ValueError("Only matching local journal sweeps can be queued")
    compare(first, second)


def _pair(previous_tag, target_tag):
    # Batch preparation can archive a finished predecessor. Never follow a reused name.
    records = {w.tag: w for w in worktrees.records()}
    previous, target = records[previous_tag], records[target_tag]
    validate(previous, target)
    return previous, target


@contextmanager
def _idle(previous):
    """Managed agents hold shared leases, including between trials."""
    with (previous.directory / "lock").open("rb") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield not any(s == previous.sweep_id for s, _ in machine_status.live())


def wait(previous_tag, target_tag, sweep_id):
    if ROOT.parent.name == "results-worktrees":
        raise ValueError("Run the waiter from your main checkout")
    if not re.fullmatch(r"[a-zA-Z0-9]+", sweep_id):
        raise ValueError("Use just the short W&B sweep ID")
    previous, target = _pair(previous_tag, target_tag)
    if sweep_id == previous.sweep_id:
        raise ValueError("Target needs its own sweep ID")
    print(f"Waiting for {previous.tag} before starting {target.tag} ({sweep_id})", flush=True)
    while True:
        with _idle(previous) as idle:
            if idle:
                break
        time.sleep(60)

    # Serialize simultaneous handovers with normal workspace commands. Only verified
    # cleanup (removed=True, ready=True) is allowed to change the predecessor.
    with (worktrees.data_dir() / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current, successor = _pair(previous_tag, target_tag)
        if current not in (previous, replace(previous, removed=True)) or successor != target:
            raise ValueError("Workspace changed while waiting. Review before retrying.")
        with _idle(current) as idle:
            if not idle:
                raise ValueError("Predecessor became active again")
        # finished() acquires its own shared lease via activate.sh.
        if not current.removed and not current.finished():
            raise ValueError(f"{current.tag} is incomplete or unverified. Check its journal.")
        with _idle(current) as idle:
            if not idle:
                raise ValueError("Predecessor became active again")
            workspace.agent_commands(successor, sweep_id, start=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predecessor_tag")
    parser.add_argument("target_tag")
    parser.add_argument("sweep_id")
    args = parser.parse_args()
    try:
        wait(args.predecessor_tag, args.target_tag, args.sweep_id)
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Sweep handover stopped: {exc}") from exc


if __name__ == "__main__":
    main()
