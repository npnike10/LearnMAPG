#!/usr/bin/env python3
"""Plot full-resolution local W&B histories; see docs/wandb_plots.md."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
import numpy as np
from wandb.proto import wandb_internal_pb2
from wandb.sdk.internal import datastore

ROOT = Path(__file__).resolve().parents[2]
# Ignore bookkeeping and per-replicate fields, not experimental parameters.
MISSING = object()

IGNORE = {"seed", "_wandb", "wandb_mode", "wandb_team", "wandb_project", "wandb_save_model"}


def clean_config(value):
    if isinstance(value, dict):
        return {k: clean_config(v) for k, v in value.items() if k not in IGNORE}
    if isinstance(value, list):
        return [clean_config(v) for v in value]
    return value


def items_to_dict(items):
    result = {}
    for item in items:
        key = item.key or ".".join(item.nested_key)
        try:
            result[key] = json.loads(item.value_json)
        except (ValueError, TypeError):
            continue
    return result


def read_run(path, metric=None, xkey="_step"):
    """Read W&B's local record stream, including all history rows (no sampling)."""
    store = datastore.DataStore()
    store.open_for_scan(str(path))
    config, history, run_id = {}, [], path.stem.removeprefix("run-")
    try:
        while True:
            raw = store.scan_data()
            if raw is None:
                break
            record = wandb_internal_pb2.Record()
            record.ParseFromString(raw)
            kind = record.WhichOneof("record_type")
            if kind == "run":
                config.update(items_to_dict(record.run.config.update))
                run_id = record.run.run_id or run_id
                if metric is None:
                    break
            elif kind == "config":
                config.update(items_to_dict(record.config.update))
            elif kind == "history" and metric is not None:
                row = items_to_dict(record.history.item)
                x, y = row.get(xkey), row.get(metric)
                if isinstance(x, (int, float)) and isinstance(y, (int, float)) and np.isfinite(x) and np.isfinite(y):
                    history.append((x, y))
    finally:
        store.close()
    return run_id, config, history


def read_metadata(path):
    store = datastore.DataStore()
    store.open_for_scan(str(path))
    try:
        while (raw := store.scan_data()) is not None:
            record = wandb_internal_pb2.Record()
            record.ParseFromString(raw)
            if record.WhichOneof("record_type") == "run":
                run = record.run
                return run.run_id, run.display_name, run.run_group, items_to_dict(run.config.update)
    finally:
        store.close()
    raise ValueError("no run record")


def select_named_runs(records, names, groups):
    """Match exact W&B display names/groups; reject missing selectors."""
    for name in names:
        if not any(r[3] == name for r in records):
            raise ValueError(f"No runs with display name {name!r}; use --list-names")
    for group in groups:
        if not any(r[4] == group for r in records):
            raise ValueError(f"No runs in W&B group {group!r}; use --list-names")
    if not names and not groups:
        return records
    return [r for r in records if r[3] in names or r[4] in groups]


def task_name(config):
    env = config.get("env", "")
    args = config.get("env_args") or {}
    detail = args.get("map_name") or args.get("key")
    return f"{env}_{detail}" if detail else str(env)


def get_config(config, key):
    value = config
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return MISSING
        value = value[part]
    return value


def parse_filter(text):
    if "=" not in text:
        raise argparse.ArgumentTypeError("filters must be KEY=VALUE")
    key, raw = text.split("=", 1)
    if raw == "<missing>":
        value = MISSING
    else:
        try:
            value = json.loads(raw)
        except ValueError:
            value = raw
    return key, value


def matches(config, filters):
    return all(get_config(config, key) == value for key, value in filters)


def prepare(history, max_step, window):
    # Duplicate steps can occur after resume; retain the last recorded value.
    points = {x: y for x, y in history if max_step is None or x <= max_step}
    if not points:
        return np.array([]), np.array([])
    x = np.array(sorted(points), dtype=float)
    y = np.array([points[t] for t in x], dtype=float)
    # Trailing moving average, applied to each replicate before aggregation.
    if window > 1:
        cumulative = np.r_[0., np.cumsum(y)]
        indices = np.arange(len(y))
        starts = np.maximum(0, indices + 1 - window)
        y = (cumulative[indices + 1] - cumulative[starts]) / (indices + 1 - starts)
    return x, y


def aggregate(runs):
    # The union preserves every observed timestep; interpolate only within a run's range.
    grid = np.unique(np.concatenate([x for x, _ in runs]))
    values = np.full((len(runs), len(grid)), np.nan)
    for i, (x, y) in enumerate(runs):
        inside = (grid >= x[0]) & (grid <= x[-1])
        values[i, inside] = np.interp(grid[inside], x, y)
    return grid, np.nanmean(values, axis=0), np.nanstd(values, axis=0), np.sum(np.isfinite(values), axis=0)


def color_for(name):
    # Hashing the method name makes the color independent of plot order/subsets.
    digest = hashlib.sha256(name.casefold().encode()).digest()
    hue = int.from_bytes(digest[:4], "big") / 2**32
    return hsv_to_rgb((hue, .72, .68))


def slug(text):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_") or "plot"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wandb-dir", type=Path, default=None, help="Override local discovery root (default: wandb/ and results/)")
    parser.add_argument("--run-name", action="append", default=[], help="Exact W&B display name; includes all matching replicates; repeatable")
    parser.add_argument("--group", action="append", default=[], help="Exact W&B group field; repeatable")
    parser.add_argument("--list-names", action="store_true", help="List display names and W&B groups with replicate counts")
    parser.add_argument("--source", choices=["local", "wandb"], default="local")
    parser.add_argument("--project", help="ENTITY/PROJECT for --source wandb (requires W&B access)")
    parser.add_argument("--list", action="store_true", help="List discovered task/algorithm combinations")
    parser.add_argument("--task", action="append", default=[], help="Exact task name from --list; repeat for multiple plots")
    parser.add_argument("--alg", action="append", default=[], help="Exact config name from --list; repeat for multiple methods")
    parser.add_argument("--filter", action="append", type=parse_filter, default=[], metavar="KEY=VALUE", help="Exact config filter, e.g. env_args.n_agents=12; repeatable")
    parser.add_argument("--alg-filter", action="append", default=[], metavar="ALG:KEY=VALUE", help="Method-specific exact config filter; repeatable")
    parser.add_argument("--metric", default="test_return_mean")
    parser.add_argument("--x-key", default="_step")
    parser.add_argument("--max-step", type=float)
    parser.add_argument("--smooth", type=int, default=1, metavar="WINDOW", help="Trailing moving average in logged points (default: 1, no smoothing)")
    parser.add_argument("--ours", default="learnmaa2c_gt", help="Exact logged algorithm name (default: learnmaa2c_gt)")
    parser.add_argument("--label", action="append", default=[], metavar="ALG=LABEL", help="Rename a method in the legend")
    parser.add_argument("--color", action="append", default=[], metavar="ALG=COLOR", help="Override a method's Matplotlib color")
    parser.add_argument("--format", nargs="+", choices=["svg", "pdf", "png"], default=["pdf"], dest="formats")
    parser.add_argument("--dpi", type=int, default=320, help="PNG resolution, at least 320 dpi")
    parser.add_argument("--output", type=Path, default=ROOT / "plots")
    parser.add_argument("--xlabel", default="Environment steps")
    parser.add_argument("--ylabel", default=None)
    parser.add_argument("--title", default=None, help="Override task title")
    args = parser.parse_args(argv)
    if args.smooth < 1 or args.dpi < 320:
        parser.error("--smooth must be positive and --dpi must be at least 320")
    if not (args.list or args.list_names or args.run_name or args.group) and (not args.task or not args.alg):
        parser.error("specify at least one --task and --alg, or use --list")
    def pairs(values):
        result = {}
        for value in values:
            if "=" not in value:
                parser.error("--label and --color require ALG=VALUE")
            k, v = value.split("=", 1)
            result[k] = v
        return result
    labels, colors = pairs(args.label), pairs(args.color)
    alg_filters = defaultdict(list)
    for spec in args.alg_filter:
        if ":" not in spec:
            parser.error("--alg-filter requires ALG:KEY=VALUE")
        alg, condition = spec.split(":", 1)
        try:
            alg_filters[alg].append(parse_filter(condition))
        except argparse.ArgumentTypeError as exc:
            parser.error(str(exc))
    records = []
    if args.source == "wandb":
        if not args.project or len(args.project.split("/")) != 2:
            parser.error("--source wandb requires --project ENTITY/PROJECT")
        import wandb
        filters = {}
        choices = [{"display_name": name} for name in args.run_name] + [{"group": group} for group in args.group]
        if choices:
            filters = {"$or": choices}
        for run in wandb.Api().runs(args.project, filters=filters):
            records.append((run, run.id, dict(run.config), run.name, run.group))
    else:
        roots = [args.wandb_dir] if args.wandb_dir else [ROOT / "wandb", ROOT / "results"]
        seen = set()
        for path in sorted({p for root in roots for p in root.glob("**/run-*.wandb")}):
            try:
                run_id, name, group, config = read_metadata(path)
                if run_id in seen:
                    continue
                seen.add(run_id)
                records.append((path, run_id, config, name, group))
            except Exception as exc:
                print(f"Warning: cannot read {path}: {exc}", file=sys.stderr)
    try:
        records = select_named_runs(records, args.run_name, args.group)
    except ValueError as exc:
        parser.error(str(exc))
    if args.list_names:
        counts = defaultdict(int)
        for _, _, config, name, group in records:
            if config.get("env"):
                counts[(name, group)] += 1
        for (name, group), count in sorted(counts.items()):
            print(f"{name}\t{count} run(s)\tgroup={group}")
        return 0
    discovered = defaultdict(list)
    for path, run_id, config, name, group in records:
        alg, task = config.get("name"), task_name(config)
        if alg and task and matches(config, args.filter) and matches(config, alg_filters[alg]):
            discovered[(task, alg)].append((path, run_id, config))
    if args.run_name or args.group:
        if not args.task:
            args.task = sorted({task for task, alg in discovered})
        if not args.alg:
            args.alg = sorted({alg for task, alg in discovered})
        if not discovered:
            parser.error("No training runs match the names/groups and filters")
        print("Matched runs: " + ", ".join(r[1] for r in records if r[2].get("env")))
    if args.list:
        for (task, alg), runs in sorted(discovered.items()):
            print(f"{task}\t{alg}\t{len(runs)} run(s)")
        return 0
    selected = {}
    errors = []
    for task in args.task:
        for alg in args.alg:
            entries = discovered.get((task, alg), [])
            if not entries:
                errors.append(f"No runs match task={task!r}, algorithm={alg!r} and filters")
                continue
            configs = defaultdict(list)
            for entry in entries:
                fingerprint = json.dumps(clean_config(entry[2]), sort_keys=True, default=str)
                configs[fingerprint].append(entry)
            if len(configs) > 1:
                def flatten(obj, prefix=""):
                    out = {}
                    for k, v in obj.items():
                        key = f"{prefix}.{k}" if prefix else k
                        if isinstance(v, dict) and v:
                            out.update(flatten(v, key))
                        else:
                            out[key] = json.dumps(v, sort_keys=True)
                    return out

                flat = [flatten(json.loads(k)) for k in configs]
                differing = [k for k in sorted(set().union(*(x.keys() for x in flat)))
                             if len({x.get(k, MISSING) for x in flat}) > 1]
                lines = [f"{task} / {alg}: {len(configs)} distinct configurations. "
                         "Choose one option below and append its filters to your command:"]
                for index, ((_, group), target) in enumerate(zip(configs.items(), flat), 1):
                    remaining = {i for i in range(len(flat)) if flat[i] != target}
                    chosen = []
                    # Greedily find a small set of fields distinguishing this config.
                    while remaining:
                        key = max(differing, key=lambda k: sum(
                            flat[i].get(k, MISSING) != target.get(k, MISSING) for i in remaining))
                        value = target.get(key, MISSING)
                        eliminated = {i for i in remaining if flat[i].get(key, MISSING) != value}
                        if not eliminated:
                            break
                        raw = "<missing>" if value is MISSING else value
                        chosen.append("--alg-filter " + shlex.quote(f"{alg}:{key}={raw}"))
                        remaining -= eliminated
                    run_ids = ", ".join(entry[1] for entry in group)
                    lines.append(f"  Option {index}: {len(group)} run(s) [{run_ids}]")
                    lines.append("    " + " ".join(chosen))
                lines.append("  <missing> selects runs where that config field is absent.")
                errors.append("\n".join(lines))
            else:
                selected[(task, alg)] = entries
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    for task in args.task:
        fig, ax = plt.subplots(figsize=(5.2, 3.5), layout="constrained")
        for alg in sorted(args.alg, key=lambda a: (not (a == args.ours or (args.ours == "learnmaa2c_gt" and a == "learnmaa2c_gt_stage_gate_mmdp")), a.casefold())):
            runs = []
            for path, run_id, _ in selected[(task, alg)]:
                try:
                    if isinstance(path, Path):
                        _, _, history = read_run(path, args.metric, args.x_key)
                    else:
                        history = [(row.get(args.x_key), row.get(args.metric)) for row in
                                   path.scan_history(keys=[args.x_key, args.metric])]
                        history = [(x, y) for x, y in history if isinstance(x, (int, float)) and
                                   isinstance(y, (int, float)) and np.isfinite(x) and np.isfinite(y)]
                    x, y = prepare(history, args.max_step, args.smooth)
                    if len(x): runs.append((x, y))
                    else: print(f"Warning: no usable {args.metric} history in {run_id}", file=sys.stderr)
                except Exception as exc:
                    print(f"Warning: cannot read history from {path}: {exc}", file=sys.stderr)
            if not runs:
                print(f"No usable histories for {task} / {alg}", file=sys.stderr)
                plt.close(fig)
                return 1
            x, mean, std, count = aggregate(runs)
            ours = alg == args.ours or (args.ours == "learnmaa2c_gt" and alg == "learnmaa2c_gt_stage_gate_mmdp")
            label = labels.get(alg, "LearnMAA2C" if ours else alg)
            if ours: label += " (ours)"
            color = colors.get(alg, color_for(alg))
            ax.plot(x, mean, color=color, label=label, linewidth=1.8)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=.18, linewidth=0)
            print(f"{task} / {alg}: {len(runs)} runs, contributing replicates per step {count.min()}–{count.max()}")
        ax.set(xlabel=args.xlabel, ylabel=args.ylabel or args.metric, title=args.title or task)
        ax.grid(True, color="#dddddd", linewidth=.6, alpha=.7)
        ax.set_axisbelow(True)
        ax.legend(frameon=False)
        for fmt in dict.fromkeys(args.formats):
            output = args.output / f"{slug(task)}_{slug(args.metric)}.{fmt}"
            fig.savefig(output, dpi=args.dpi, bbox_inches="tight")
            print(f"Saved {output}")
        plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
