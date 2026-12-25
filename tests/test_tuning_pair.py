"""Exercise local seed supervision with short Python processes and no training."""

import os
from pathlib import Path
import sys
import time

import pytest

from tuning.pair import run_pair


CHILD = r"""
import json, os, socket, sys, time
from pathlib import Path

rank = int(os.environ["RANK"])
mode = os.environ["MODE"]
channel = socket.socket(fileno=int(os.environ["EPYMARL_CONTROL_FD"]))
replies = channel.makefile("rb")
if mode == "crash":
    # Simulate an environment worker that inherited the control socket.
    worker = os.fork()
    if not worker:
        time.sleep(5)
        os._exit(0)
    Path(os.environ["PID_FILE"]).write_text(str(worker))
    os._exit(17)
if mode == "idle":
    time.sleep(5)
for i in range(21):
    step = i * 100 + (rank if i else 0)
    event = dict(index=i, step=step, value=rank - i / 2)
    if i == 2:
        if mode == "missing":
            sys.exit(0)
        if mode == "truncated":
            channel.sendall(b'{"index":')
            sys.exit(0)
        if mode == "bad_json":
            channel.sendall(b'??\n')
            sys.exit(0)
        if mode == "duplicate":
            event["index"] = 1
        if mode == "skipped":
            event["index"] = 3
        if mode == "step":
            event["step"] = 100
        if mode == "nan":
            event["value"] = float("nan")
    line = (json.dumps(event) + "\n").encode()
    if mode == "slow" and i < 6:
        time.sleep(.1)
    if mode == "split":
        channel.sendall(line[:6])
        time.sleep(.002)
        line = line[6:]
    channel.sendall(line)
    if i in (5, 10):
        reply = replies.readline()
        if reply == b"prune\n":
            break
        assert reply == b"continue\n"
if mode == "extra":
    channel.sendall(line)
if mode == "hang":
    time.sleep(5)
if mode == "failed_exit":
    sys.exit(23)
channel.shutdown(socket.SHUT_WR)
assert replies.read() == b"", "Unexpected decision outside pruning milestones"
"""


def simulate(left="", right="", *, on_pair=lambda a, b: True, timeout=3, **options):
    envs = [dict(RANK=str(rank), MODE=mode, **options)
            for rank, mode in enumerate([left, right])]
    commands = [[sys.executable, "-c", CHILD]] * 2
    return run_pair(commands, envs, on_pair=on_pair, timeout=timeout)


@pytest.mark.parametrize("stop", [5, 10, None])
def test_pairing_preserves_order_and_both_exit_cleanly(stop):
    seen = []

    def decide(left, right):
        i = len(seen)
        assert left == dict(index=i, step=i * 100, value=-i / 2)
        assert right == dict(index=i, step=i * 100 + bool(i), value=1 - i / 2)
        seen.append(i)
        return i != stop

    assert simulate("split", on_pair=decide) is (stop is None)
    assert seen == list(range((stop or 20) + 1))


@pytest.mark.parametrize("mode", [
    "missing", "truncated", "bad_json", "duplicate", "skipped", "step", "nan", "extra",
])
def test_invalid_stream_rejected(mode):
    with pytest.raises(RuntimeError):
        simulate(mode)


@pytest.mark.parametrize("stop", [5, 20])
def test_nonzero_exit_invalidates_even_a_final_score_or_prune(stop):
    with pytest.raises(RuntimeError, match="exited with code 23"):
        simulate("failed_exit", on_pair=lambda a, b: stop == 20 or a["index"] != stop)


def test_waiting_at_barrier_is_not_idle():
    assert simulate("", "slow", timeout=.45)


@pytest.mark.parametrize("index,decision", [(5, None), (0, False), (20, False)])
def test_bad_decision_never_counts_as_a_clean_prune(index, decision):
    with pytest.raises(RuntimeError, match=f"at evaluation {index}"):
        simulate(on_pair=lambda a, b: decision if a["index"] == index else True)


@pytest.mark.parametrize("mode", ["idle", "hang"])
def test_idle_or_failed_shutdown_times_out(mode):
    with pytest.raises(TimeoutError):
        simulate(mode, "slow", timeout=.45)


def test_worker_holding_socket_does_not_hide_seed_crash(tmp_path):
    pid_file = tmp_path / "worker"
    with pytest.raises(RuntimeError, match="exited with code 17"):
        simulate("crash", "idle", PID_FILE=str(pid_file))
    stat = Path("/proc") / pid_file.read_text() / "stat"
    # A terminated orphan can briefly remain as a zombie before init reaps it.
    for _ in range(100):
        try:
            if stat.read_text().split()[2] == "Z":
                return
        except FileNotFoundError:
            return
        time.sleep(.01)
    pytest.fail("Environment worker still running")


def test_callback_interrupt_and_second_launch_failure_clean_up(monkeypatch):
    import tuning.pair as pair

    processes = []
    popen = pair.subprocess.Popen

    def record(*args, **kwargs):
        processes.append(popen(*args, **kwargs))
        return processes[-1]

    def interrupt(left, right):
        raise KeyboardInterrupt

    monkeypatch.setattr(pair.subprocess, "Popen", record)
    with pytest.raises(KeyboardInterrupt):
        simulate(on_pair=interrupt)
    with pytest.raises(FileNotFoundError):
        run_pair([[sys.executable, "-c", "import time; time.sleep(5)"], ["/nonexistent"]],
                 [{}, {}], on_pair=interrupt, timeout=2)
    assert len(processes) == 3
    for process in processes:
        assert process.returncode is not None
        with pytest.raises(ProcessLookupError):
            os.killpg(process.pid, 0)
