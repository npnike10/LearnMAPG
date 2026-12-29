"""Local, read-only Linux status. No W&B API calls or training instrumentation."""

from collections import Counter, defaultdict
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import time

from .config import ROOT


def _recent_rate(path):
    """Training steps per elapsed second between up to six recent Sacred log messages."""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 256 * 1024))
        points = re.findall(rb"(\d\d):(\d\d):(\d\d)\].*?Recent Stats \| t_env:\s*(\d+)",
                            stream.read())[-6:]
    if len(points) < 2:
        return None
    times, steps = [], []
    for point in points:
        h, m, s, step = map(int, point)
        times.append(3600 * h + 60 * m + s)
        steps.append(step)
    elapsed = (times[-1] - times[0]) % 86400
    if elapsed and steps[-1] > steps[0]:
        return (steps[-1] - steps[0]) / elapsed


def _seed_rate(cwd, env):
    run_id = env.get("WANDB_RUN_ID", "")
    if run_id.isalnum():
        root = Path(env.get("WANDB_DIR", cwd))
        for directory in ("wandb", ".wandb"):
            for path in (root / directory).glob(f"run-*-{run_id}/files/output.log"):
                return _recent_rate(path)


def processes():
    """Inspect only this user's local processes. Do not log arguments or credentials."""
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if entry.stat().st_uid == os.getuid():
                yield entry, (entry / "cwd").readlink()
        except OSError:
            continue  # Exited during inspection or inaccessible.


def live():
    """Include manual agents and managed agents. Group seeds by sweep and GPU."""
    rows = defaultdict(lambda: {"agents": 0, "seeds": 0, "rates": [], "task": ""})
    seen_seeds = set()
    for proc, cwd in processes():
        try:
            args = (proc / "cmdline").read_bytes().decode(errors="replace").strip("\0").split("\0")
            agent = "agent" in args and any(Path(a).name == "wandb" for a in args[:4])
            if not agent and "src/main.py" not in args:
                continue
            env = dict(item.split("=", 1) for item in
                       (proc / "environ").read_text(errors="replace").split("\0") if "=" in item)
            if agent:
                sweep = next((s.rsplit("/", 1)[-1] for s in args if "/Marginal-Rewards/" in s), "")
            elif env.get("WANDB_JOB_TYPE") == "tuning-seed":
                sweep = env.get("TUNING_SWEEP_ID")
                if not sweep:
                    # Unmanaged agents also spawn each seed via the W&B wrapper.
                    ppid = (proc / "status").read_text().split("PPid:")[1].split()[0]
                    parent = (proc.parent / ppid / "environ").read_text(errors="replace")
                    sweep = next((s.split("=", 1)[1] for s in parent.split("\0")
                                  if s.startswith("WANDB_SWEEP_ID=")), "")
            else:
                continue
            if not sweep or not sweep.isalnum():
                continue
            # Forked environment workers inherit the trainer's argv and W&B run ID.
            if not agent and env.get("WANDB_RUN_ID"):
                seed = (sweep, env["WANDB_RUN_ID"])
                if seed in seen_seeds:
                    continue
                seen_seeds.add(seed)
            device = env.get("CUDA_VISIBLE_DEVICES", "inherit") or "cpu"
            row = rows[sweep, device]
            if agent:
                row["agents"] += 1
            else:
                row["seeds"] += 1
                row["task"] = " ".join(a.split("=", 1)[1] for a in args
                                       if a.startswith(("--config=", "--env-config=", "env_args.key=")))
                rate = _seed_rate(cwd, env)
                if rate is not None:
                    row["rates"].append(rate)
        except (OSError, IndexError):
            continue
    return rows


def _hardware():
    def cpu():
        line = Path("/proc/stat").read_text().splitlines()[0]
        fields = list(map(int, line.split()[1:9]))
        return sum(fields), fields[3] + fields[4]

    total, idle = cpu()
    time.sleep(.25)
    now, rest = cpu()
    memory = dict(re.findall(r"^(MemTotal|MemAvailable):\s+(\d+)", Path("/proc/meminfo").read_text(),
                             re.MULTILINE))
    cpu_load = 100 * (1 - (rest - idle) / max(1, now - total))
    print(f"{socket.gethostname()} | CPU {cpu_load:.0f}% busy | RAM {int(memory['MemAvailable']) / 2**20:.1f} GiB available"
          f" | disk {shutil.disk_usage(ROOT).free / 2**30:.1f} GiB free")
    fields = "index,name,utilization.gpu,temperature.gpu,memory.used,memory.total"
    for query in (fields + ",clocks_event_reasons.sw_thermal_slowdown", fields):
        try:
            result = subprocess.run(["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader"],
                                    capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            break
        if result.returncode:
            continue
        for line in result.stdout.splitlines():
            gpu, name, util, temp, used, capacity, *flags = line.split(", ")
            warning = " | THERMAL SLOWDOWN: avoid adding load" if flags == ["Active"] else ""
            print(f"GPU {gpu} {name} | {util} busy | {temp}°C | {used}/{capacity}{warning}")
        return
    print("GPU telemetry unavailable")


def show(workspaces):
    _hardware()
    rows = live()
    for (sweep, device), item in sorted(rows.items()):
        speeds = ", ".join(f"{n:.0f}" for n in item["rates"]) or "pending"
        print(f"{sweep} | {item['task']} | device {device} | {item['agents']} agents | "
              f"{item['seeds']} seeds | recent steps/s per seed: {speeds}")
    if not rows:
        print("No local tuning processes detected.")
    for w in workspaces:
        state = w.sweep_id or ("unbound" if w.ready else "setup incomplete")
        if not w.sweep_id and (w.directory / "batch.id").exists():
            sid = (w.directory / "batch.id").read_text().strip()
            state = f"pending {sid}" if sid else "unconfirmed creation"
            if (w.directory / "queue.log").exists():
                state += f" | check queue-{w.name} or {w.directory / 'queue.log'}"
        print(f"{w.name} | {w.machine} | {w.revision[:8]} | {state} | "
              f"planned devices {w.devices}")
    return rows


def allocation(workspaces, rows):
    """Include live unmanaged agents once, plus planned slots in each open workspace."""
    ids = {w.sweep_id for w in workspaces}
    count = Counter(str(d) if d is not None else "inherit" for w in workspaces for d in w.devices)
    for (sweep, device), item in rows.items():
        if sweep not in ids:
            count[device] += max(item["agents"], (item["seeds"] + 1) // 2)
    for device, pairs in sorted(count.items()):
        sharing = " | WARNING: shared GPU" if device.isdigit() and pairs > 1 else ""
        print(f"Device {device}: {pairs} planned agents, {2*pairs} seed processes{sharing}")
