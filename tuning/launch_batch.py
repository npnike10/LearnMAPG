"""Prepare local reviews, or explicitly launch the reviewed rows of a batch."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

from . import plan, wait_for_sweep, workspace, worktrees
from .config import PROJECT, ROOT, canonical, load, revision


def create_sweep():
    """Called only in the pinned workspace after an explicit launch request."""
    import wandb

    directory = Path(os.environ["TUNING_WORKSPACE"])
    config = load(os.environ["CFG"])
    # If the connection drops after W&B receives the request, do not submit again.
    path = directory / "batch.id"
    path.touch(exist_ok=False)
    sweep_id = wandb.sweep(sweep=config, entity=os.environ["WANDB_ENTITY"], project=PROJECT)
    if not re.fullmatch(r"[A-Za-z0-9]+", sweep_id):
        raise ValueError("Unexpected W&B response. Check the project before retrying.")
    worktrees._write(path, sweep_id + "\n")


def assignment(w):
    path = w.directory / "batch.id"
    if not path.exists():
        w.run("""python -c 'from tuning.launch_batch import create_sweep; create_sweep()'""")
    sweep_id = path.read_text().strip()
    if not re.fullmatch(r"[A-Za-z0-9]+", sweep_id):
        raise ValueError(f"Unconfirmed creation for {w.name}. Check W&B before retrying.")
    print(f"{w.name} | W&B {sweep_id}", flush=True)
    return sweep_id


def schedule(previous, target, sweep_id):
    session = "queue-" + target.name
    log = target.directory / "queue.log"
    sessions = subprocess.run(["tmux", "list-sessions", "-F", "#{session_name}"],
                              capture_output=True, text=True)
    if session in sessions.stdout.splitlines():
        print(f"{session} exists. Check {log}")
        return
    target.run(f"python -m tuning.check_assignment {sweep_id}")
    command = shlex.join([sys.executable, "-u", "-m", "tuning.wait_for_sweep",
                          previous.tag, target.tag, sweep_id])
    subprocess.run(["tmux", "new-session", "-d", "-s", session, "-c", ROOT, "bash", "-c",
                    f"exec {command} >> {shlex.quote(str(log))} 2>&1"], check=True)
    print(f"Queued after {previous.name} ({previous.sweep_id}). Log at {log}", flush=True)


def predecessor(name, records):
    if not name:
        return None
    matches = [w for w in records if w.name == name and w.sweep_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one local assignment for {name}. Check workspace status.")
    return matches[0]


def review(p, w, previous, launch):
    if (not w.ready or w.started or w.sweep_id or w.machine != p.machine
            or w.devices != p.devices or w.threads != p.threads or w.revision != revision()
            or canonical(load(w.config)) != canonical(p.spec)):
        raise ValueError(f"Workspace differs for {w.name}. Review it before launching.")
    if previous:
        wait_for_sweep.validate(previous, w)
    path = w.directory / "review.yaml"
    state = w.directory / "batch.json"
    record = dict(target=w.tag, revision=w.revision, entity=w.entity, devices=w.devices,
                  threads=w.threads, after=previous.tag if previous else None,
                  prior_id=previous.sweep_id if previous else None,
                  review=hashlib.sha256(path.read_bytes()).hexdigest())
    if launch or (w.directory / "batch.id").exists():
        if not state.is_file() or json.loads(state.read_text()) != record:
            raise ValueError(f"Review changed or missing for {w.name}. Prepare again.")
        w.run("true")  # Check the pinned revision, YAML digest and local.env.
    else:
        worktrees._write(state, json.dumps(record, indent=2) + "\n")
    when = f"after {previous.name} ({previous.sweep_id})" if previous else "immediate"
    print(f"{w.name} | {when} | {w.devices}\n{path}", flush=True)


def batch(plans, *, launch):
    if not launch:
        workspace.prepare(plans, show_instructions=False)
    elif not shutil.which("tmux"):
        raise ValueError("Install tmux before launching")
    current = worktrees.active()
    records = list(worktrees.records())
    todo = []
    for p in plans:
        w = current.get(p.name)
        if not w:
            raise ValueError(f"Missing workspace {p.name}. Prepare the batch first.")
        if w.started:
            print(f"Skipping already started {w.name} ({w.sweep_id}).")
            continue
        previous = predecessor(p.after, records)
        review(p, w, previous, launch)
        todo.append((w, previous))
    if not launch:
        print("Verification passed. Review the listed files before using --launch.")
        return
    # Check every local review before the first W&B request.
    for w, previous in todo:
        sweep_id = assignment(w)
        if previous:
            schedule(previous, w, sweep_id)
        else:
            workspace.agent_commands(w, sweep_id, start=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--machine", required=True)
    parser.add_argument("--launch", action="store_true",
                        help="Create W&B sweeps and start or queue all reviewed local rows")
    args = parser.parse_args()
    try:
        if ROOT.parent.name == "results-worktrees":
            raise ValueError("Use the main checkout")
        plans = plan.batch(args.path, args.machine)
        directory = worktrees.data_dir()
        directory.mkdir(parents=True, exist_ok=True)
        with worktrees.exclusive(directory / ".lock"):
            batch(plans, launch=args.launch)
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Batch stopped: {exc}") from exc


if __name__ == "__main__":
    main()
