"""Preflight must fail before launching a W&B agent or registering an Optuna trial."""

import os
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

from tuning import check_assignment, config, verify

pytest.importorskip("optuna")
psycopg = pytest.importorskip("psycopg")


@pytest.fixture
def connect(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr(psycopg, "connect", mock)
    return mock


def _sweep(machine=None):
    spec, _ = config.build("mappo", "lbf", 10_000_000, [1000, 2000], machine=machine)
    return SimpleNamespace(config=spec, state="RUNNING")


@pytest.mark.parametrize("url", [None, "", "sqlite:///private"])
def test_no_database_fallback(monkeypatch, connect, url):
    if url is None:
        monkeypatch.delenv("TUNING_STORAGE_URL", raising=False)
    else:
        monkeypatch.setenv("TUNING_STORAGE_URL", url)
    sweep = _sweep()
    with pytest.raises(ValueError, match="TUNING_STORAGE_URL"):
        check_assignment.check(sweep, sweep.config)
    connect.assert_not_called()


@pytest.mark.parametrize("read_only", [True, False])
def test_login_checks_server_without_writes(monkeypatch, connect, read_only):
    monkeypatch.setenv("TUNING_STORAGE_URL", "postgresql+psycopg://host/db")
    connection = connect.return_value.__enter__.return_value
    connection.execute.return_value.fetchone.return_value = (read_only,)
    sweep = _sweep()
    if read_only:
        with pytest.raises(ValueError, match="read-only"):
            check_assignment.check(sweep, sweep.config)
    else:
        check_assignment.check(sweep, sweep.config)
    connect.assert_called_once_with("postgresql://host/db", connect_timeout=5)
    connection.execute.assert_called_once_with("SELECT current_setting('transaction_read_only')::boolean")
    connect.return_value.__exit__.assert_called_once()


@pytest.mark.parametrize("failure", ["connect", "query"])
def test_agent_terminal_rechecks_credentials_and_redacts_errors(monkeypatch, connect, failure):
    monkeypatch.setattr(sys, "argv", ["check_assignment", "--storage-only"])
    monkeypatch.setitem(sys.modules, "wandb", None)
    url = "postgresql://user:private@host/db"
    monkeypatch.setenv("TUNING_STORAGE_URL", url)
    operation = connect if failure == "connect" else connect.return_value.__enter__.return_value.execute
    operation.side_effect = psycopg.OperationalError(f"login failed for {url}")
    with pytest.raises(ValueError, match="TUNING_STORAGE_URL") as caught:
        check_assignment.main()
    assert "private" not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize("machine", ["titan", None])
def test_review_offline_and_guard_direct_agents(tmp_path, monkeypatch, connect, capsys, machine):
    monkeypatch.delenv("TUNING_STORAGE_URL", raising=False)
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    monkeypatch.setattr(verify, "revision", lambda: "test")
    sweep = _sweep(machine)
    path = tmp_path / "sweep.yaml"
    path.write_text(yaml.safe_dump(sweep.config))
    verify.review(path, sweep_id="abc")
    commands = [s for s in capsys.readouterr().out.splitlines() if "wandb agent" in s]
    assert commands
    for command in commands:
        assert command.startswith("python -m tuning.check_assignment --storage-only && ") == (machine is None)
    if machine:
        check_assignment.check(sweep, sweep.config)
    connect.assert_not_called()


def test_postgres_preflight_on_disposable_database(monkeypatch):
    url = os.getenv("TUNING_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("TUNING_TEST_POSTGRES_URL is unset")
    monkeypatch.setenv("TUNING_STORAGE_URL", url)
    check_assignment.check_storage()
