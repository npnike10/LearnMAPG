"""Synthetic paired scores only. Set TUNING_TEST_POSTGRES_URL for an isolated test DB."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from threading import Barrier, Event
from uuid import uuid4

import pytest

pytest.importorskip("optuna")
from tuning.storage import read_study, run_trial


@pytest.fixture(params=["journal", "postgres"])
def backend(request, tmp_path):
    settings = {"study_name": f"test_{uuid4().hex}", "journal_dir": tmp_path}
    if request.param == "postgres":
        url = os.environ.get("TUNING_TEST_POSTGRES_URL")
        if not url:
            pytest.skip("TUNING_TEST_POSTGRES_URL is unset")
        settings["storage_url"] = url
    return settings


def _pair(settings, parent, objective, protocol="p1"):
    return run_trial(**settings, protocol_id=protocol, objective=objective,
                     metadata={"parent_run_id": parent, "params": {"lr": 0.001}})


def _scores(first, second, final):
    def objective(decide):
        if decide(1, first) and decide(2, second):
            return final
        return None

    return objective


def test_shared_study_does_not_lock_during_objective(backend):
    barrier = Barrier(4, timeout=20)

    def objective(decide):
        barrier.wait()
        # Equal scores are promoted by Optuna, including ties at the cutoff.
        assert decide(1, 1)
        assert decide(2, 2)
        return -3

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda i: _pair(backend, str(i), objective), range(4)))
    rows = read_study(**backend)
    assert rows == sorted(results, key=lambda r: r["trial_number"])
    assert [row["trial_number"] for row in rows] == list(range(4))
    assert {row["metadata"]["parent_run_id"] for row in rows} == {"0", "1", "2", "3"}
    for row in rows:
        assert row["state"] == "COMPLETE" and row["final_auc"] == -3
        assert row["protocol_id"] == "p1"
        assert row["metadata"]["params"] == {"lr": 0.001}
        assert row["decisions"] == [
            {"step": 1, "mean_auc": 1, "continue": True},
            {"step": 2, "mean_auc": 2, "continue": True},
        ]
    json.dumps(rows, allow_nan=False)


def test_no_duplicate_parent_or_protocol_drift(backend):
    def submit(_):
        try:
            return _pair(backend, "r1", _scores(1, 2, 3))
        except ValueError as exc:
            assert "Duplicate parent_run_id" in str(exc)
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(bool(result) for result in pool.map(submit, [0, 1])) == 1
    with pytest.raises(ValueError, match="protocol"):
        _pair(backend, "r2", _scores(1, 2, 3), protocol="other")
    assert len(read_study(**backend)) == 1


def test_atomic_trial_cap_and_result_snapshot(backend):
    refused = Event()

    def submit(parent):
        data = {}

        def objective(decide):
            # The other parent must be refused even while this trial is RUNNING.
            assert refused.wait(timeout=20)
            assert decide(1, 1) and decide(2, 2)
            data.update(curves=[[(0, 0), (4, 1)], [(0, 0), (4, 2)]], scores=[2, 4])
            return 3

        try:
            result = _pair(dict(backend, max_trials=1, result_data=data), parent, objective)
            data.clear()
            return result
        except ValueError as exc:
            assert "cap reached" in str(exc)
            refused.set()
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        winner, = (row for row in pool.map(submit, ["a", "b"]) if row)
    assert winner["result_data"] == {
        "curves": [[[0, 0], [4, 1]], [[0, 0], [4, 2]]], "scores": [2, 4]
    }
    assert read_study(**backend) == [winner]


@pytest.mark.parametrize("cap", [0, -1, True, 3.5])
def test_trial_cap_requires_a_positive_integer(tmp_path, cap):
    settings = {"study_name": "invalid", "journal_dir": tmp_path, "max_trials": cap}
    with pytest.raises(ValueError, match="max_trials"):
        _pair(settings, "bad", _scores(1, 2, 3))
    assert not list(tmp_path.iterdir())


def test_hyperband_brackets_and_final_auc(tmp_path):
    # Under Optuna 4.5 the first three trial numbers here use bracket 0,
    # the fourth uses bracket 2, which has no pruning before the final horizon.
    settings = {"study_name": "pair_114", "journal_dir": tmp_path}
    first = _pair(settings, "a", _scores(20, 20, -10))
    partial = {"curves": [[[0, 10]], [[0, 10]]], "scores": [10, 10]}
    early = _pair(dict(settings, result_data=partial), "b", _scores(10, 50, 100))
    late = _pair(settings, "c", _scores(30, 15, 100))
    full = _pair(settings, "d", _scores(1, 2, -20))
    assert [r["state"] for r in (first, early, late, full)] == [
        "COMPLETE", "PRUNED", "PRUNED", "COMPLETE"
    ]
    assert early["final_auc"] is late["final_auc"] is None
    assert early["result_data"] == partial
    assert len(early["decisions"]) == 1 and len(late["decisions"]) == 2
    assert early["decisions"][-1]["continue"] is late["decisions"][-1]["continue"] is False
    assert read_study(**settings) == [first, early, late, full]


@pytest.mark.parametrize("objective", [
    lambda decide: 5,
    lambda decide: decide(2, 1),
    lambda decide: decide(1, 1) and decide(1, 1),
    _scores(float("inf"), 1, 3),
    _scores(1, float("nan"), 3),
    _scores(1, 2, float("nan")),
    _scores(1, 2, None),
])
def test_invalid_scores_are_failures(tmp_path, objective):
    settings = {"study_name": "invalid", "journal_dir": tmp_path}
    with pytest.raises(ValueError):
        _pair(settings, "bad", objective)
    row, = read_study(**settings)
    assert row["state"] == "FAIL" and row["final_auc"] is None


def test_interrupted_pair_has_no_final_score(backend):
    def abort(decide):
        assert decide(1, 30)
        raise RuntimeError("lost seed")

    with pytest.raises(RuntimeError, match="lost seed"):
        _pair(dict(backend, result_data={"curves": [[]]}, max_trials=1), "aborted", abort)
    with pytest.raises(ValueError, match="cap reached"):
        _pair(dict(backend, max_trials=1), "other", _scores(1, 2, 3))
    row, = read_study(**backend)
    assert row["state"] == "FAIL" and row["final_auc"] is None
    assert row["result_data"] is None
    assert row["decisions"] == [{"step": 1, "mean_auc": 30, "continue": True}]


def test_no_silent_fallback_to_local_storage(tmp_path):
    with pytest.raises(ValueError, match="PostgreSQL"):
        read_study(study_name="x", storage_url="sqlite:///", journal_dir=tmp_path)
    with pytest.raises(KeyError):
        read_study(study_name="x", journal_dir=tmp_path)
    assert not list(tmp_path.iterdir())
