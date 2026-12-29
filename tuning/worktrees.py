"""Pinned Git worktrees. Only temporary code lives outside the main results directory."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
from pathlib import Path
import re
import secrets
import shlex
import socket
import subprocess
import sys

import yaml

from . import machine_status
from .config import ROOT, constants, revision
from .plan import identifier
from .verify import agent_environment


def data_dir():
    return ROOT / "results/tuning/workspaces"


def _git(path, *args):
    return subprocess.check_output(["git", "-C", path, *args], text=True).strip()


def _write(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


@contextmanager
def exclusive(path):
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Busy, leaving untouched: {path.parent.name}") from exc
        yield


def team():
    env = ROOT / "local.env"
    if not env.exists():
        with env.open("x") as out:
            env.chmod(0o600)
            out.write((ROOT / "local.env.example").read_text())
    # Read the exported team only. Credentials never go in plans, manifests or commands.
    entity = subprocess.check_output(
        ["bash", "-c", 'source ./local.env >/dev/null && printf %s "${WANDB_ENTITY:-}"'],
        cwd=ROOT, text=True).strip()
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", entity):
        raise ValueError(f"Set WANDB_ENTITY in {env}, then repeat preparation")
    return entity


def environment():
    """Never reinstall packages in the environment of a live worker."""
    key = hashlib.sha256(str((sys.base_prefix, sys.version)).encode())
    for path in sorted([ROOT / "tuning/setup.sh", ROOT / "tuning/requirements.txt",
                        *ROOT.glob("requirements*.txt")]):
        key.update(path.name.encode() + b"\0" + path.read_bytes())
    directory = ROOT / "results/tuning/envs" / key.hexdigest()[:20]
    directory.mkdir(parents=True, exist_ok=True)
    venv = directory / "venv"
    if not (directory / "ready").exists():
        log = directory / "setup.log"
        print(f"Preparing dependencies once. Log at {log}", flush=True)
        with log.open("w") as output:
            result = subprocess.run(["bash", "tuning/setup.sh", venv], cwd=ROOT, stdout=output,
                                    stderr=subprocess.STDOUT)
        if result.returncode:
            raise ValueError(f"Setup failed. Check {log} and your base EPyMARL environment.")
        (directory / "ready").touch()
    if not (venv / "bin/python").is_file():
        raise ValueError(f"Missing Python in {venv}")
    return venv


@dataclass
class Workspace:
    tag: str
    name: str
    host: str
    machine: str
    devices: list
    threads: int
    revision: str
    entity: str
    venv: str
    sweep_id: str = ""
    ready: bool = False
    started: bool = False
    removed: bool = False

    @property
    def directory(self):
        return data_dir() / self.tag

    @property
    def tree(self):
        return ROOT / "results-worktrees" / self.tag

    @property
    def config(self):
        return self.directory / "sweep.yaml"

    @property
    def activate(self):
        return self.tree / "tuning/activate.sh"

    def save(self):
        _write(self.directory / "workspace.json", json.dumps(asdict(self), indent=2) + "\n")

    def _variables(self, filename, values):
        lines = [f"export {k}={shlex.quote(str(v))}\n" for k, v in values.items()]
        _write(self.directory / filename, "".join(lines))

    def initialize(self, spec):
        self.directory.mkdir(mode=0o700)
        self.config.write_text(yaml.safe_dump(spec, sort_keys=False))
        (self.directory / "lock").touch()
        subprocess.run(["git", "worktree", "add", "--quiet", "--detach", self.tree, self.revision],
                       cwd=ROOT, check=True)
        (self.tree / "results").symlink_to(ROOT / "results", target_is_directory=True)
        self.save()
        self._variables("review.env", dict(
            TUNING_VENV=self.venv, TUNING_ENTITY=self.entity, TUNING_REVISION=self.revision,
            TUNING_PROTOCOL=constants(spec)["tune_id"],
            TUNING_CONFIG_HASH=hashlib.sha256(self.config.read_bytes()).hexdigest()))
        self.write_review()
        self.ready = True
        self.save()

    def write_review(self):
        # The plan can override the machine defaults even before the first assignment.
        allocation = dict(machine=self.machine, devices=self.devices, threads=self.threads)
        self.run("python -m tuning.review", input=json.dumps(allocation), text=True)

    def run(self, command, **kwargs):
        # Run checks under the pinned interpreter. Never create a sweep here.
        return subprocess.run(["bash", "-c", 'source "$1" && ' + command, "check", self.activate],
                              cwd=ROOT, check=True, **kwargs)

    def prepare_slots(self):
        """Write device settings for preflight without binding a W&B sweep."""
        for i, device in enumerate(self.devices, 1):
            values = agent_environment(self.machine, device, self.threads)
            self._variables(f"agent-{i}.env", values)

    def finished(self):
        if not self.ready or not self.sweep_id:
            return False
        try:
            self.run('python -m tuning.report "$CFG" ' + shlex.quote(self.sweep_id) +
                     ' --check-complete', stdout=subprocess.DEVNULL)
            return True
        except subprocess.CalledProcessError:
            return False

    def remove(self, *, incomplete=False):
        """Never force removal. A shared lease covers even agents waiting for a trial."""
        if self.host != socket.gethostname() or self.tree.is_symlink():
            raise ValueError("Workspace host or path has changed")
        # Skip busy workspaces before opening their journal. The verifier uses a
        # shared lock, so reacquire the exclusive lock before actually deleting.
        with exclusive(self.directory / "lock"):
            self.check_tree()
        if not incomplete and not self.finished():
            raise ValueError(f"{self.name} is incomplete or unverified. Keeping for review.")
        with exclusive(self.directory / "lock"):
            self.check_tree()
            subprocess.run(["git", "worktree", "remove", self.tree], cwd=ROOT, check=True)
            self.removed = True
            self.ready = not incomplete
            self.save()
            print(f"Removed temporary checkout for {self.name}. Kept {self.directory}")

    def check_tree(self):
        tree = self.tree
        if (tree.resolve() != tree or not (tree / ".git").is_file()
                or _git(tree, "rev-parse", "--show-toplevel") != str(tree)
                or _git(tree, "rev-parse", "HEAD") != self.revision
                or _git(tree, "branch", "--show-current")):
            raise ValueError(f"Expected the original detached checkout at {tree}")
        if any(cwd == tree or tree in cwd.parents for _, cwd in machine_status.processes()):
            raise ValueError(f"A process still uses {tree}")
        # --others without --exclude-standard includes ignored output and local files.
        extra = _git(tree, "ls-files", "-z", "--others").split("\0")
        if (any(p and p != "results" for p in extra)
                or (tree / "results").readlink() != ROOT / "results"
                or _git(tree, "status", "--porcelain")):
            raise ValueError(f"Local changes or extra files in {tree}. Keeping for review.")


def records():
    for path in sorted(data_dir().glob("*/workspace.json")):
        item = Workspace(**json.loads(path.read_text()))
        if (identifier(item.tag) != path.parent.name or path.parent.is_symlink()
                or not re.fullmatch(r"[a-zA-Z0-9_-]+-[0-9a-f]{12}", item.tag)):
            raise ValueError(f"Invalid workspace path {path}")
        if item.host == socket.gethostname():
            yield item


def active():
    return {item.name: item for item in records() if not item.removed}


def create(plan, entity, venv):
    item = Workspace(f"{plan.name}-{secrets.token_hex(6)}", plan.name, socket.gethostname(),
                     plan.machine, plan.devices, plan.threads, revision(), entity, str(venv))
    item.initialize(plan.spec)
    return item
