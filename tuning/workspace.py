"""Prepare, inspect or retire sweep worktrees. Only an explicit start launches agents."""

import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from . import machine_status, plan, worktrees
from .config import PROJECT, ROOT, constants, load, revision


def activation(w, slot="review"):
    return f"source {shlex.quote(str(w.activate))} {slot}"


def instructions(w):
    print(f"\n{w.name} | {w.revision[:8]} | {w.machine} | devices {w.devices}")
    if not w.ready:
        print("Preparation incomplete. Check the workspace before retrying.")
        return
    if w.sweep_id:
        print(f"Already assigned {w.sweep_id}. Do not create a second sweep.")
        return
    print("Verification passed. Open the review in your editor or run")
    print(shlex.join(["cat", str(w.directory / "review.yaml")]))
    print(f"W&B configuration: {w.config}")
    if (w.directory / "batch.json").exists():
        print("Prepared for a manual batch launch. Use tuning.launch_batch with the reviewed plan.")
        return
    print("Create once after review")
    print(f'({activation(w)} && python -m wandb sweep --entity "$WANDB_ENTITY" '
          f'--project {PROJECT} "$CFG")')
    print("Start the agents in tmux with the returned ID")
    print(f"python -m tuning.workspace start {w.name} YOUR_ID")


def agent_commands(w, sweep_id, *, start=False):
    if not re.fullmatch(r"[a-zA-Z0-9]+", sweep_id):
        raise ValueError("Use just the short W&B sweep ID")
    if not w.ready or (w.sweep_id and w.sweep_id != sweep_id):
        raise ValueError(f"Cannot assign {sweep_id} to {w.name}. Check workspace status.")
    if any(x.sweep_id == sweep_id and x.tag != w.tag for x in worktrees.records()):
        raise ValueError(f"{sweep_id} is already assigned to another workspace")
    session = f"tune-{w.name}"
    if start:
        sessions = subprocess.run(["tmux", "list-sessions", "-F", "#{session_name}"],
                                  capture_output=True, text=True)
        if (session in sessions.stdout.splitlines() or w.started
                or any(s == sweep_id for s, _ in machine_status.live())):
            raise ValueError(f"Already started or session exists. Check tmux ls and {session}.")
    elif not w.sweep_id:
        raise ValueError(f"No sweep assigned to {w.name}. Use start for the first launch.")

    w.run(f"python -m tuning.check_assignment {sweep_id}")
    # A tmux server may have a different environment from the review terminal.
    distributed = constants(load(w.config))["tune_backend"] == "postgresql"
    storage_check = "python -m tuning.check_assignment --storage-only && " if distributed else ""
    commands = [f'({activation(w, f"agent-{i}")} && {storage_check}'
                f'TUNING_SWEEP_ID={sweep_id} python -m wandb agent '
                f'"$WANDB_ENTITY/{PROJECT}/{sweep_id}")' for i in range(1, len(w.devices)+1)]
    if not start:
        print(f"\n{w.name} | {w.sweep_id} | run each missing line once in its own tmux window")
        for command, device in zip(commands, w.devices):
            print(f"{command}  # device {device}")
        return
    # Failed preflight leaves a new workspace free to rebalance and retry.
    w.prepare_slots()
    for i in range(1, len(w.devices) + 1):
        subprocess.run(["bash", "-c", activation(w, f"agent-{i}")], cwd=ROOT, check=True)
    w.sweep_id = sweep_id
    w.save()
    for i, command in enumerate(commands, 1):
        window = ["new-session", "-d", "-s", session] if i == 1 else [
            "new-window", "-d", "-t", f"={session}:"]
        # Keep failures visible. The subshell drops its workspace lease on exit.
        shell = command + ' || { echo "Agent exited with an error. Press Enter to close."; read -r; }'
        subprocess.run(["tmux", *window, "-n", f"agent-{i}", "-c", ROOT, "bash", "-c", shell],
                       check=True)
        if i == 1:
            w.started = True  # A partial tmux failure must never replay the first assignment.
            w.save()
            action = "switch-client" if os.getenv("TMUX") else "attach"
            print(f"Monitor with tmux {action} -t {session}")
    print(f"Opened {len(commands)} windows for {sweep_id}. Detach with Ctrl+b, then d.")


def overview(items):
    items = list(items)
    rows = machine_status.show(items)
    machine_status.allocation(items, rows)


def clean_finished():
    for w in worktrees.active().values():
        if not w.sweep_id:
            continue
        try:
            w.remove()
        except (ValueError, OSError, subprocess.CalledProcessError) as exc:
            print(f"Keeping {w.name}: {exc}")


def prepare(plans, *, batch=False, show_instructions=True):
    entity = worktrees.team()
    rev = revision()
    if batch:
        clean_finished()
    current = worktrees.active()
    todo = []
    prepared = []
    for p in plans:
        w = current.get(p.name)
        if w:
            if w.sweep_id and batch:
                print(f"Keeping {w.name} on {w.revision[:8]} with ID {w.sweep_id}. "
                      "Use a different name for a separate sweep.")
                continue
            if (not w.ready or w.machine != p.machine or w.entity != entity
                    or load(w.config) != p.spec or w.revision != rev
                    or (w.sweep_id and w.devices != p.devices)):
                raise ValueError(f"{p.name} already exists with other settings or revision. "
                                 "Use status and review it first.")
            if not w.sweep_id:
                if ((w.directory / "batch.id").exists()
                        and (w.devices != p.devices or w.threads != p.threads)):
                    raise ValueError(f"{w.name} has a pending assignment. Keep its allocation.")
                w.devices = p.devices
                w.threads = p.threads
                w.write_review()
                w.save()
            prepared.append(w)
        elif any(x.removed and x.name == p.name and x.sweep_id and x.ready
                 and x.entity == entity and load(x.config) == p.spec for x in worktrees.records()):
            print(f"Already archived {p.name}. To retune, choose a new name.")
        else:
            todo.append(p)
    if todo:
        venv = worktrees.environment()
        for p in todo:
            if revision() != rev:
                raise ValueError("Main changed while preparing. Check status before continuing.")
            w = worktrees.create(p, entity, venv)
            current[w.name] = w
            prepared.append(w)
    overview(current.values())
    if show_instructions:
        for w in prepared:
            instructions(w)


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    single = subs.add_parser("prepare", help="Prepare a sweep from a reviewed YAML")
    single.add_argument("algorithm")
    single.add_argument("family")
    single.add_argument("--machine")
    single.add_argument("--devices", nargs="+", help="One device per agent, e.g. 0 1 or cpu cpu")
    single.add_argument("--name")
    source = single.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path)
    source.add_argument("--match", help="Match this reference algorithm's task, budget and seeds")
    batch = subs.add_parser("batch", help="Prepare this host's rows of a multi-machine plan")
    batch.add_argument("path", type=Path)
    batch.add_argument("--machine", required=True)
    subs.add_parser("status", help="Show active local sweeps and hardware readings")
    for key, help_text in (("agents", "Print individual commands for manual recovery"),
                           ("start", "Start this sweep's W&B agents in tmux now")):
        agents = subs.add_parser(key, help=help_text)
        agents.add_argument("name")
        agents.add_argument("sweep_id")
    clean = subs.add_parser("clean", help="Retire a verified finished workspace")
    target = clean.add_mutually_exclusive_group(required=True)
    target.add_argument("name", nargs="?")
    target.add_argument("--finished", action="store_true", help="Check all managed workspaces")
    clean.add_argument("--incomplete", action="store_true",
                       help="Explicitly retire an abandoned workspace after review. Keep all data.")
    if argv and argv[0] not in subs.choices and not argv[0].startswith("-"):
        argv = ["prepare", *argv]
    args = parser.parse_args(argv)
    if args.action == "clean" and args.finished and args.incomplete:
        parser.error("--incomplete requires a single workspace name")
    return args


def main():
    args = parse(sys.argv[1:])
    try:
        if args.action == "status":
            overview(worktrees.active().values())
            return
        if ROOT.parent.name == "results-worktrees":
            raise ValueError("Manage workspaces from your main checkout")
        path = worktrees.data_dir()
        path.mkdir(parents=True, exist_ok=True)
        with worktrees.exclusive(path / ".lock"):
            if args.action == "prepare":
                prepare([plan.resolve(args.algorithm, args.family, machine=args.machine,
                                      devices=args.devices, name=args.name, match=args.match,
                                      config=args.config)])
            elif args.action == "batch":
                plans = plan.batch(args.path, args.machine)
                if any(p.after for p in plans):
                    raise ValueError("This batch has dependencies. Prepare with python -m "
                                     "tuning.launch_batch PATH --machine HOST")
                prepare(plans, batch=True)
            elif args.action == "clean" and args.finished:
                clean_finished()
            else:
                items = worktrees.active()
                w = items.get(args.name)
                if not w:
                    raise ValueError(f"Unknown workspace {args.name}. Check status.")
                if args.action in ("agents", "start"):
                    if not w.sweep_id and (w.directory / "batch.json").exists():
                        raise ValueError("Use tuning.launch_batch with the reviewed plan")
                    overview(items.values())
                    agent_commands(w, args.sweep_id, start=args.action == "start")
                else:
                    w.remove(incomplete=args.incomplete)
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Workspace: {exc}") from exc


if __name__ == "__main__":
    main()
