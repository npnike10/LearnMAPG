"""Local handover tests with real file leases, fake agents and no W&B calls."""

from dataclasses import replace
import fcntl
import socket
from unittest.mock import Mock

import pytest
import yaml

from tuning import config, wait_for_sweep as waiter, worktrees


@pytest.fixture
def pair(tmp_path, monkeypatch):
    monkeypatch.setattr(worktrees, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(waiter.machine_status, "live", lambda: {})
    monkeypatch.setattr(waiter.workspace, "agent_commands", Mock())
    monkeypatch.setattr(worktrees.Workspace, "finished", Mock(return_value=True))
    monkeypatch.setattr(waiter.time, "sleep", lambda _: pytest.fail("Unexpected wait"))
    previous = worktrees.Workspace("first-aaaaaaaaaaaa", "first", socket.gethostname(),
                                  "omen", ["cpu"], 1, "old", "team", "venv", "abc", True, True)
    target = replace(previous, tag="next-bbbbbbbbbbbb", name="next", revision="new",
                     sweep_id="", started=False)
    for w, algo in ((previous, "mappo"), (target, "drmappo")):
        w.directory.mkdir()
        (w.directory / "lock").touch()
        spec, _ = config.build(algo, "vmas_dropout", 5_000_000, [1000, 2000],
                               machine=w.machine, count=15)
        w.config.write_text(yaml.safe_dump(spec))
        w.save()
    return previous, target


def test_handover_waits_for_lease_and_seed_then_starts_once(pair, monkeypatch):
    previous, target = pair
    global_lock = worktrees.data_dir() / ".lock"
    lease = (previous.directory / "lock").open("rb")
    fcntl.flock(lease, fcntl.LOCK_SH)
    live = {("abc", "cpu"): {"seeds": 1}, ("other", "cpu"): {"agents": 1}}
    monkeypatch.setattr(waiter.machine_status, "live", lambda: live)

    def sleep(seconds):
        with worktrees.exclusive(global_lock):
            previous.finished.assert_not_called()
            if not lease.closed:
                lease.close()
            else:
                del live["abc", "cpu"]

    def check_complete():
        with (previous.directory / "lock").open("rb") as handle:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return True

    def start(*args, **kwargs):
        for path in (global_lock, previous.directory / "lock"):
            with pytest.raises(ValueError, match="Busy"), worktrees.exclusive(path):
                pytest.fail("Missing lock during dispatch")

    previous.finished.side_effect = check_complete
    waiter.workspace.agent_commands.side_effect = start
    monkeypatch.setattr(waiter.time, "sleep", sleep)
    waiter.wait(previous.tag, target.tag, "xyz")
    assert lease.closed and ("abc", "cpu") not in live
    previous.finished.assert_called_once()
    waiter.workspace.agent_commands.assert_called_once_with(target, "xyz", start=True)


def test_only_verified_archive_is_accepted(pair):
    previous, target = pair
    replace(previous, removed=True, ready=False).save()
    with pytest.raises(ValueError, match="Predecessor"):
        waiter.wait(previous.tag, target.tag, "xyz")
    replace(previous, removed=True).save()
    waiter.wait(previous.tag, target.tag, "xyz")
    previous.finished.assert_not_called()
    waiter.workspace.agent_commands.assert_called_once_with(target, "xyz", start=True)


@pytest.mark.parametrize("changes", [
    dict(machine="titan"), dict(host="other"), dict(entity="other"), dict(devices=[0]),
    dict(threads=2), dict(sweep_id="bound"), dict(started=True), dict(ready=False), dict(removed=True),
])
def test_rejects_incompatible_target(pair, changes):
    previous, target = pair
    with pytest.raises(ValueError):
        waiter.validate(previous, replace(target, **changes))


@pytest.mark.parametrize("key,value", [
    ("tune_backend", "postgresql"), ("tune_family", "lbf"), ("tune_machine", "titan"),
    ("tune_seed_a", 999), ("env_args.n_agents", 8),
])
def test_rejects_incompatible_sweep(pair, key, value):
    previous, target = pair
    spec = config.load(target.config)
    spec["parameters"][key]["value"] = value
    target.config.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError):
        waiter.wait(previous.tag, target.tag, "xyz")
    waiter.workspace.agent_commands.assert_not_called()


def test_allows_verified_cleanup_during_wait_only(pair, monkeypatch):
    previous, target = pair
    live = {("abc", "cpu"): {}}
    monkeypatch.setattr(waiter.machine_status, "live", lambda: live)

    def cleanup(seconds):
        live.clear()
        replace(previous, removed=True).save()

    monkeypatch.setattr(waiter.time, "sleep", cleanup)
    waiter.wait(previous.tag, target.tag, "xyz")
    previous.finished.assert_not_called()
    waiter.workspace.agent_commands.assert_called_once_with(target, "xyz", start=True)


def test_fails_closed_on_reassignment(pair, monkeypatch):
    previous, target = pair
    monkeypatch.setattr(waiter.machine_status, "live", Mock(side_effect=[{("abc", "cpu"): {}}, {}]))
    monkeypatch.setattr(waiter.time, "sleep", lambda _: replace(target, revision="changed").save())
    with pytest.raises(ValueError, match="changed"):
        waiter.wait(previous.tag, target.tag, "xyz")
    waiter.workspace.agent_commands.assert_not_called()


def test_incomplete_journal(pair):
    previous, target = pair
    previous.finished.return_value = False
    with pytest.raises(ValueError, match="incomplete"):
        waiter.wait(previous.tag, target.tag, "xyz")
    waiter.workspace.agent_commands.assert_not_called()


def test_blocks_predecessor_reactivation_during_verification(pair, monkeypatch):
    previous, target = pair
    live = {}
    monkeypatch.setattr(waiter.machine_status, "live", lambda: live)

    def check_complete():
        live["abc", "cpu"] = {"agents": 1}
        return True

    previous.finished.side_effect = check_complete
    with pytest.raises(ValueError, match="active again"):
        waiter.wait(previous.tag, target.tag, "xyz")
    waiter.workspace.agent_commands.assert_not_called()


def test_no_replay_when_dispatch_fails(pair):
    previous, target = pair
    waiter.workspace.agent_commands.side_effect = OSError("partial tmux failure")
    with pytest.raises(OSError, match="partial"):
        waiter.wait(previous.tag, target.tag, "xyz")
    waiter.workspace.agent_commands.assert_called_once_with(target, "xyz", start=True)
