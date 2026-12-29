"""Resolve single sweeps and multi-host lists before creating any worktrees."""

from dataclasses import dataclass
from pathlib import Path
import re

from .config import HERE, build, load
from .verify import compare, profiles, verify


@dataclass
class Plan:
    name: str
    machine: str
    devices: list
    threads: int
    spec: dict
    after: str | None = None


def identifier(text):
    if not isinstance(text, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", text):
        raise ValueError(f"Invalid name {text!r}. Use letters, digits, hyphens and underscores.")
    return text


def device(value):
    if value == "cpu":
        return value
    if (type(value) is int and value >= 0) or (isinstance(value, str) and value.isdecimal()):
        return int(value)
    raise ValueError(f"Expected a nonnegative GPU number or cpu, got {value!r}")


def resolve(algorithm, family, *, machine=None, devices=None, name=None, match=None, config=None,
            after=None):
    """Only an explicit match borrows the task budget from a different algorithm."""
    algorithm, family = identifier(algorithm), identifier(family)
    name = identifier(name or f"{algorithm}_{family}")
    if after is not None and identifier(after) == name:
        raise ValueError("A sweep cannot wait for itself")
    source = identifier(match or algorithm)
    if config and match:
        raise ValueError("Choose either a sweep config or a reference algorithm")
    path = Path(config) if config else HERE / "sweeps" / f"{source}_{family}.yaml"
    spec = load(path)
    original, _ = verify(spec)
    if (original["tune_algorithm"], original["tune_family"]) != (source, family):
        raise ValueError(f"{path} does not describe {source}/{family}")
    distributed = original["tune_backend"] == "postgresql"
    machine = machine or original["tune_machine"]
    if match or (not distributed and machine != original["tune_machine"]):
        spec, _ = build(algorithm, family, original["t_max"],
                        [original["tune_seed_a"], original["tune_seed_b"]],
                        count=original["tune_count"], machine=None if distributed else machine)
    values, _ = verify(spec)
    compare(original, values)
    profile = profiles(values).get(machine)
    if profile is None:
        raise ValueError(f"Choose a valid --machine for {name}")
    if devices is None:
        devices = profile["devices"]
    else:
        if not isinstance(devices, list) or not devices:
            raise ValueError("devices must be a nonempty list, e.g. [0, 1] or [cpu, cpu]")
        devices = [device(d) for d in devices]
    if len(devices) > spec["run_cap"]:
        raise ValueError(f"More agents than configurations for {name}")
    return Plan(name, machine, devices, profile["threads"], spec, after)


def batch(path, machine):
    data = load(path)
    if not isinstance(data, dict) or set(data) - {"algorithm", "match", "sweeps"}:
        raise ValueError("Expected a plan with sweeps and optional algorithm and match")
    rows = data.get("sweeps")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty sweeps list")
    plans = {}
    for row in rows:
        if (not isinstance(row, dict) or not row.get("machine") or not row.get("family")
                or set(row) - {"algorithm", "family", "machine", "devices", "name", "match", "config",
                               "after"}):
            raise ValueError(f"Invalid sweep row: {row!r}")
        args = {**{k: data[k] for k in ("algorithm", "match") if k in data}, **row}
        if not args.get("algorithm"):
            raise ValueError("Specify an algorithm in the plan or on each row")
        plan = resolve(**args)
        if plan.name in plans:
            raise ValueError(f"Duplicate sweep {plan.name}. Use a unique name per sweep.")
        plans[plan.name] = plan
    predecessors = [p.after for p in plans.values() if p.after]
    if set(predecessors).intersection(plans) or len(set(predecessors)) != len(predecessors):
        raise ValueError("Each queued sweep needs a distinct predecessor outside this batch")
    selected = [p for p in plans.values() if p.machine == machine]
    if not selected:
        raise ValueError(f"No sweeps assigned to {machine} in {path}")
    return selected
