"""Supervise two local training processes for a single tuning trial."""

from contextlib import ExitStack, suppress
import json
import math
import os
import select
import signal
import socket
import subprocess
import time


class _Seed:
    def __init__(self, command, environment, resources, timeout):
        parent, child = socket.socketpair()
        self.channel = resources.enter_context(parent)
        with child:
            fd = child.fileno()
            self.process = subprocess.Popen(
                command, env={**environment, "EPYMARL_CONTROL_FD": str(fd)},
                pass_fds=(fd,), start_new_session=True,
            )
            resources.callback(self.close)
        self.deadline = time.monotonic() + timeout
        self.buffer = b""
        self.events = []

    def close(self):
        # A failed training process may leave workers holding its socket.
        # Address its whole session's process group even if the leader exited.
        proc = self.process
        if proc is None:
            return
        if proc.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            with suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=1)
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        self.process = None

    def _record(self, line, limit):
        index = len(self.events)
        try:
            event = json.loads(line)
        except ValueError as exc:
            raise RuntimeError(f"Malformed evaluation {index}") from exc
        if (not isinstance(event, dict) or type(event.get("index")) is not int
                or event["index"] != index or index > limit):
            raise RuntimeError(f"Unexpected evaluation, expected index {index} up to {limit}")
        step, value = event.get("step"), event.get("value")
        minimum = self.events[-1]["step"] + 1 if self.events else 0
        if type(step) is not int or step < minimum or (index == 0 and step != 0):
            raise RuntimeError(f"Invalid step at evaluation {index}")
        if type(value) not in (float, int) or not math.isfinite(value):
            raise RuntimeError(f"Invalid score at evaluation {index}")
        self.events.append(event)

    def drain(self, limit, final, timeout):
        # Check the leader separately from EOF, then drain its last messages.
        code = self.process.poll()
        if code not in (None, 0):
            raise RuntimeError(f"Seed process {self.process.pid} exited with code {code}")
        while self.channel.fileno() >= 0:
            try:
                data = self.channel.recv(4096, socket.MSG_DONTWAIT)
            except BlockingIOError:
                break
            if not data:
                self.channel.close()
                break
            self.buffer += data
            while b"\n" in self.buffer:
                line, self.buffer = self.buffer.split(b"\n", 1)
                self._record(line, limit)
                self.deadline = time.monotonic() + timeout
            if len(self.buffer) > 4096:
                raise RuntimeError("Oversized evaluation message")
        if code == 0 or self.channel.fileno() < 0:
            if not final or len(self.events) != limit + 1 or self.buffer:
                raise RuntimeError(f"Incomplete seed stream after {len(self.events)} evaluations")
            if code == 0:
                self.channel.close()
                self.close()


def run_pair(commands: list[list[str]], environments: list[dict], *, on_pair, timeout: float) -> bool:
    """Return True for a completed pair or False for a clean, coordinated prune."""
    if len(commands) != 2 or len(environments) != 2:
        raise ValueError("A trial requires two seed commands and environments")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("A positive finite timeout is required")
    with ExitStack() as resources:
        seeds = [_Seed(cmd, env, resources, timeout) for cmd, env in zip(commands, environments)]
        index, limit, pruned = 0, 5, False
        while True:
            active = [s for s in seeds if s.process is not None]
            if not active:
                return not pruned
            # At a barrier only the lagging seed has an idle deadline. Both
            # processes must still exit promptly after the terminal decision.
            final = pruned or limit == 20
            deadline = min(s.deadline for s in active if final or len(s.events) <= limit)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Seed idle for {timeout:g}s while awaiting evaluation or exit")
            channels = [s.channel for s in active if s.channel.fileno() >= 0]
            select.select(channels, [], [], min(remaining, 0.2))
            for seed in active:
                seed.drain(limit, final, timeout)
            while all(len(s.events) > index for s in seeds):
                keep = on_pair(seeds[0].events[index], seeds[1].events[index])
                if not isinstance(keep, bool):
                    raise RuntimeError(f"Missing or invalid decision at evaluation {index}")
                if index in (5, 10):
                    pruned = not keep
                    for seed in seeds:
                        seed.channel.sendall(b"continue\n" if keep else b"prune\n")
                        seed.deadline = time.monotonic() + timeout
                    if keep:
                        limit *= 2
                elif not keep:
                    raise RuntimeError(f"Invalid pruning request at evaluation {index}")
                index += 1
