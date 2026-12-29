"""Offline end-to-end tests with no W&B API calls or policy training."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import shlex
import sys
from types import SimpleNamespace

import pytest
import yaml

pytest.importorskip("optuna")

from tuning import best, report, wrapper
from tuning.config import METRIC, PROJECT, build, constants
from tuning.storage import read_study

# Run the actual socket protocol, simulating two different rollout lengths.
CHILD = """
import os, sys
from contextlib import ExitStack
from types import SimpleNamespace
sys.path.insert(0, 'src')
from utils.run_control import RunControl
assert 'WANDB_SWEEP_ID' not in os.environ and 'TUNING_STORAGE_URL' not in os.environ
assert os.environ['WANDB_PROJECT'] == 'Marginal-Rewards'
args = SimpleNamespace(t_max=40000, test_interval=1000, batch_size_run=10,
                       test_nepisode=100, common_reward=True, test_initial=True, test_final=True)
logger = SimpleNamespace(stats={'test_return_mean': [], 'rewards_r_mean': []})
offset = int(sys.argv[1]) == 201
with ExitStack() as stack:
    control = RunControl.from_env(args, stack)
    for i in range(21):
        step = i*1000 + (offset and i > 0)
        logger.stats['test_return_mean'].append((step, float(sys.argv[2])+2*offset))
        # Reward model diagnostics deliberately rank the trials in reverse.
        logger.stats['rewards_r_mean'].append((step, -float(sys.argv[2])))
        if not control.evaluated(step, logger):
            break
"""


def parent(spec, index):
    run = SimpleNamespace(
        config=dict(constants(spec), lr=.0001*(index+1), entropy_coef=.009, eps_clip=.2, q_nstep=5),
        entity="team", project=PROJECT, sweep_id="mock123", id=f"parent{index}", summary={}, events=[])
    run.log = lambda event, **kw: run.events.append(event)
    return run


@pytest.mark.parametrize("algorithm", ["mappo", "drmappo"])
def test_two_children_per_trial_to_winner(monkeypatch, tmp_path, algorithm):
    monkeypatch.setattr(wrapper, "ROOT", tmp_path)
    monkeypatch.delenv("TUNING_JOURNAL_DIR", raising=False)
    monkeypatch.delenv("TUNING_BEST_PARAMS", raising=False)
    monkeypatch.setattr(wrapper, "revision", lambda: "mock-revision")
    monkeypatch.setenv("TUNING_MACHINE", "omen")
    monkeypatch.setenv("TUNING_STORAGE_URL", "private")
    monkeypatch.setenv("WANDB_SWEEP_ID", "mock123")
    monkeypatch.setenv("TUNING_IDLE_SECONDS", "10")
    spec, _ = build(algorithm, "lbf", 40000, [101, 201], machine="omen")
    # Decreasing performance ensures the first configuration wins and some are pruned.
    monkeypatch.setattr(wrapper, "training_command", lambda python, params, seed: [
        sys.executable, "-c", CHILD, str(seed), str(10 - round(params["lr"] * 10000))])
    records = []
    child_ids = set()
    index = tmp_path / "results/tuning/best_params.json"
    for i in range(10):
        assert not index.exists()
        run = parent(spec, i)
        if algorithm == "drmappo":
            run.config["lr_R"] = .005 / (i + 1)
            run.config["grad_norm_"] = 1  # W&B returns an integer for this fixed float.
        result = wrapper.execute(run)
        if algorithm == "drmappo":
            assert type(result["metadata"]["params"]["grad_norm_"]) is float
            assert type(run.config["grad_norm_"]) is int
        records.append(result)
        child_ids.update(run.summary["seed_run_ids"])
        assert [e["evaluation_index"] for e in run.events if "evaluation_index" in e] == [
            5, 10, 20][:len(result["result_data"]["scores"])]
        published = [e[METRIC] for e in run.events if METRIC in e]
        expected = [(10-i)*20000] if result["state"] == "COMPLETE" else []
        assert published == expected
    assert len(child_ids) == 20
    assert any(r["state"] == "PRUNED" for r in records)
    assert json.loads(index.read_text()) == {algorithm: {"lbf": {
        "sweep_id": "mock123", "run_id": "parent0",
        "lr": .0001, "entropy_coef": .009, "q_nstep": 5, "eps_clip": .2,
        **({"lr_R": .005} if algorithm == "drmappo" else {}),
    }}}
    stored = read_study(**wrapper.study_options("mock123", constants(spec)))
    assert records == stored
    summary = report.summarize(spec, stored)
    assert summary["winner"]["parent_run_id"] == "parent0"
    assert summary["winner"]["mean_return"] == 10
    assert summary["training_steps"] == sum(
        sum(t["result_data"]["scores"][-1]["actual_steps"]) for t in stored)
    incomplete = report.summarize(spec, stored[:-1])
    assert incomplete["winner"] is None and incomplete["training_steps"] is None
    for state in ("RUNNING", "FAIL"):
        assert report.summarize(spec, [*stored[1:], {**stored[0], "state": state}])["winner"] is None
    corrupt = deepcopy(stored)
    corrupt[0]["result_data"]["curves"][0][0]["value"] = 123
    with pytest.raises(ValueError, match="raw curves"):
        report.summarize(spec, corrupt)
    changed = deepcopy(stored)
    changed[0]["protocol_id"] = "other"
    with pytest.raises(ValueError, match="Mixed protocols"):
        report.summarize(spec, changed)
    # A pruned last finisher must still trigger selection. Ties prefer the lower trial number.
    tied = deepcopy(stored)
    for row in tied:
        if row["state"] == "COMPLETE":
            row["final_auc"] = row["result_data"]["scores"][-1]["mean_auc"] = -1
    tied.sort(key=lambda t: (t["state"], -t["trial_number"]))
    assert tied[-1]["state"] == "PRUNED"
    assert best.select_winner(spec, tied)["trial_number"] == 0
    tied[0]["result_data"]["scores"][-1]["cutoff"] = 5000
    with pytest.raises(ValueError, match="final score"):
        best.select_winner(spec, tied)


def test_best_params_concurrent_sweeps_and_retuning(monkeypatch, tmp_path):
    path = tmp_path / "shared" / "best.json"
    monkeypatch.setenv("TUNING_BEST_PARAMS", str(path))
    spec, _ = build("mappo", "lbf", 40000, [101, 201], machine="omen")

    def save(algorithm, family, sweep, **options):
        params = dict(parent(spec, 0).config, tune_algorithm=algorithm, tune_family=family)
        best.save_best(tmp_path, spec, sweep, dict(parent_run_id="p", params=params), **options)

    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(save, alg, family, "first") for alg, family in
                [("mappo", "lbf"), ("mappo", "vmas_dropout"), ("other", "lbf")]]
        for job in jobs:
            job.result()
    before = path.read_bytes()
    save("mappo", "lbf", "otherSweep")
    assert path.read_bytes() == before
    save("mappo", "lbf", "retune", replace=True)
    save("mappo", "lbf", "old")
    data = json.loads(path.read_text())
    assert data["mappo"]["lbf"]["sweep_id"] == "retune"
    assert data["mappo"]["vmas_dropout"]["sweep_id"] == data["other"]["lbf"]["sweep_id"] == "first"
    path.write_text("invalid")
    with pytest.raises(json.JSONDecodeError):
        save("mappo", "lbf", "another")
    assert path.read_text() == "invalid"


def test_smoke_before_or_after_paper_sweep_keeps_paper_winner(tmp_path, monkeypatch):
    monkeypatch.delenv("TUNING_BEST_PARAMS", raising=False)
    reference = tmp_path / "tuning/sweeps/mappo_lbf.yaml"
    reference.parent.mkdir(parents=True)
    spec, _ = build("mappo", "lbf", 10_000_000, [1000, 2000], count=15, machine="titan")
    reference.write_text(yaml.safe_dump(spec))
    path = tmp_path / "results/tuning/best_params.json"

    def finish(sweep_id, horizon=10_000_000, seeds=(1000, 2000), count=15):
        spec, _ = build("mappo", "lbf", horizon, seeds, count=count, machine="omen")
        winner = dict(parent_run_id="p", params=parent(spec, 0).config)
        best.save_best(tmp_path, spec, sweep_id, winner)

    finish("short", horizon=40_000)
    finish("testseeds", seeds=(91000, 92000))
    finish("fewer", count=10)
    assert not path.exists()
    finish("paper")
    before = path.read_bytes()
    assert json.loads(before)["mappo"]["lbf"]["sweep_id"] == "paper"
    finish("short", horizon=40_000)
    finish("duplicate")
    assert path.read_bytes() == before


def test_final_commands_have_independent_seeds_and_no_pruning():
    spec, _ = build("mappo", "vmas", 40000, [101, 201])
    values = parent(spec, 0).config
    commands = report.final_commands(values, [301, 401])
    for seed, command in zip((301, 401), commands):
        tokens = shlex.split(command)
        assert tokens[:3] == ["EPYMARL_EVAL_INTERVALS=40", "python", "src/main.py"]
        assert f"seed={seed}" in tokens and "t_max=40000" in tokens
        assert "target_update_interval_or_tau=0.01" in tokens
        assert not any(t.startswith(("tune_", "save_model=")) for t in tokens)
    with pytest.raises(ValueError, match="Overlapping"):
        report.final_commands(values, [106])


def test_wrong_machine_project_db_and_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(wrapper, "ROOT", tmp_path)
    monkeypatch.delenv("TUNING_JOURNAL_DIR", raising=False)
    monkeypatch.setattr(wrapper, "revision", lambda: "mock")
    spec, _ = build("mappo", "vmas", 40000, [101, 201], machine="titan")
    run = parent(spec, 0)
    monkeypatch.setenv("TUNING_MACHINE", "omen")
    with pytest.raises(ValueError, match="machine"):
        wrapper.execute(run)
    run.project = "different"
    with pytest.raises(ValueError, match="project"):
        wrapper.execute(run)
    monkeypatch.delenv("TUNING_STORAGE_URL", raising=False)
    with pytest.raises(ValueError, match="TUNING_STORAGE_URL"):
        wrapper.study_options("test", {"tune_backend": "postgresql"})
    monkeypatch.setenv("TUNING_MACHINE", "titan")
    run.project = PROJECT

    def crash(*a, **kw):
        raise RuntimeError("simulated worker failure")

    monkeypatch.setattr(wrapper, "run_pair", crash)
    with pytest.raises(RuntimeError, match="simulated"):
        wrapper.execute(run)
    assert not run.events
    assert read_study(**wrapper.study_options(run.sweep_id, run.config))[0]["state"] == "FAIL"
