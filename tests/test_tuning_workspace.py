"""Offline workspace lifecycle tests. The disposable repos have a local W&B test double."""

import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import pytest
import yaml

from tuning import check_assignment, config, machine_status, plan


def test_example_plan_and_distributed_option(tmp_path):
    batches = [plan.batch(config.HERE / "batch.example.yaml", host)
               for host in ("titan", "omen", "europa", "a4000")]
    assert sorted(map(len, batches)) == [1, 1, 2, 2]
    path = tmp_path / "shared.yaml"
    spec, _ = config.build("mappo", "lbf", 10_000_000, [1000, 2000], count=15)
    path.write_text(yaml.safe_dump(spec))
    for host in ("titan", "a4000"):
        assert plan.resolve("mappo", "lbf", config=path, machine=host).spec == spec


def test_batch_all_hosts_validate_before_filtering(tmp_path):
    path = tmp_path / "batch.yaml"
    rows = [dict(family="lbf", machine="a4000", devices=[2, 3]),
            dict(family="vmas_sampling", machine="titan", devices=["cpu", "cpu"])]
    path.write_text(yaml.safe_dump(dict(algorithm="mappo", sweeps=rows)))
    first, = plan.batch(path, "a4000")
    second, = plan.batch(path, "titan")
    assert first.devices == [2, 3] and second.devices == ["cpu"] * 2
    assert first.spec == config.build("mappo", "lbf", 10_000_000, [1000, 2000],
                                     machine="a4000", count=15)[0]
    assert second.spec == config.load(config.HERE / "sweeps/mappo_vmas_sampling.yaml")
    with pytest.raises(ValueError, match="No sweeps"):
        plan.batch(path, "omen")
    rows[1]["devices"] = [-1]
    path.write_text(yaml.safe_dump(dict(algorithm="mappo", sweeps=rows)))
    with pytest.raises(ValueError, match="GPU"):
        plan.batch(path, "a4000")
    path.write_text(yaml.safe_dump(dict(algorithm="mappo", sweeps=[rows[0], rows[0]])))
    with pytest.raises(ValueError, match="Duplicate"):
        plan.batch(path, "a4000")


def test_match_preserves_budget_and_uses_destination_search(monkeypatch):
    # Simulate an approved new algorithm preset without adding a test algorithm.
    original = config._file

    def read(directory, name):
        if name == "new_method":
            data = original(directory, "mappo")
            data["search"]["lr"]["min"] = .00005
            return data
        return original(directory, name)

    monkeypatch.setattr(config, "_file", read)
    job = plan.resolve("new_method", "lbf", machine="omen", match="mappo")
    values = config.constants(job.spec)
    assert values["tune_algorithm"] == "new_method"
    assert job.spec["parameters"]["lr"]["min"] == .00005
    assert (values["t_max"], values["tune_count"]) == (10_000_000, 15)
    assert (values["tune_seed_a"], values["tune_seed_b"]) == (1000, 2000)


def test_preflight_and_status(tmp_path, capsys):
    spec = plan.resolve("mappo", "lbf").spec
    check_assignment.check(SimpleNamespace(config=spec, state="RUNNING"), spec)
    with pytest.raises(ValueError, match="different"):
        check_assignment.check(SimpleNamespace(config={}, state="RUNNING"), spec)
    with pytest.raises(ValueError, match="different"):
        check_assignment.check(SimpleNamespace(config=dict(spec, run_cap=123), state="RUNNING"), spec)
    with pytest.raises(ValueError, match="PAUSED"):
        check_assignment.check(SimpleNamespace(config=spec, state="PAUSED"), spec)
    log = tmp_path / "output.log"
    log.write_text("[INFO 23:59:55] my_main Recent Stats | t_env:    10000 | Episode: 10\n"
                   "[INFO 00:00:05] my_main Recent Stats | t_env:    30100 | Episode: 40\n")
    assert machine_status._recent_rate(log) == 2010
    rows = {("abc", "0"): {"agents": 1, "seeds": 2}, ("other", "1"): {"agents": 1, "seeds": 2}}
    machine_status.allocation([SimpleNamespace(sweep_id="abc", devices=[0, 1])], rows)
    out = capsys.readouterr().out
    assert "Device 0: 1 planned" in out and "Device 1: 2 planned" in out
    assert "shared GPU" in out


FAKE_WANDB = """
import json, os, sys, time
from pathlib import Path
import yaml
class Api:
    def sweep(self, path):
        assert path == "example/Marginal-Rewards/abc123"
        self.config = yaml.safe_load(Path(os.environ['CFG']).read_text())
        self.state = "RUNNING"
        return self
if __name__ == "__main__":
    assert sys.argv[1:] == ["agent", "example/Marginal-Rewards/abc123"]
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert os.environ['OMP_NUM_THREADS'] == '1'
    assert os.environ['TUNING_MACHINE'] == 'titan'
    assert os.environ['TUNING_SWEEP_ID'] == 'abc123'
    assert os.environ['WANDB_ENTITY'] == 'example'
    assert os.environ['WANDB_PROJECT'] == 'Marginal-Rewards'
    root = Path(os.environ['WANDB_DIR'])
    assert Path('results').resolve() == root / 'results'
    assert Path.cwd().parent == root / 'results-worktrees'
    (root / 'wandb').mkdir(exist_ok=True)
    (root / 'wandb' / str(os.getpid())).touch()
    for i in range(200):
        if (root / 'done').exists():
            break
        time.sleep(.1)
"""


def run(repo, *args, ok=True):
    result = subprocess.run(args, cwd=repo, text=True, capture_output=True, timeout=45)
    assert (result.returncode == 0) == ok, (result.stdout, result.stderr)
    return result.stdout + result.stderr


def cli(repo, *args, ok=True):
    return run(repo, sys.executable, "-B", "-m", "tuning.workspace", *args, ok=ok)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    # No package installation, login, or real agent in any test.
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.delenv("TMUX", raising=False)
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("WANDB_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    for key in ("TUNING_JOURNAL_DIR", "TUNING_BEST_PARAMS"):
        monkeypatch.delenv(key, raising=False)
    root = tmp_path / "main checkout"
    root.mkdir()
    for name in ("tuning", "src/config"):
        shutil.copytree(config.ROOT / name, root / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in (".gitignore", "local.env.example"):
        shutil.copy(config.ROOT / name, root)
    (root / "local.env").write_text("export WANDB_ENTITY=example\nexport WANDB_API_KEY=secret-test-only\n")
    (root / "wandb.py").write_text(FAKE_WANDB)
    (root / "tuning/setup.sh").write_text(
        'set -eu\nmkdir -p "$1/bin"\necho setup >> results/tuning/setups\n'
        f'ln -s {shlex.quote(sys.executable)} "$1/bin/python"\n'
        f'echo "export PATH={Path(sys.executable).parent}:\\$PATH" > "$1/bin/activate"\n')
    (root / "batch.yaml").write_text(
        "algorithm: mappo\nsweeps:\n"
        "  - {family: lbf, machine: titan, devices: [cpu, cpu]}\n"
        "  - {family: vmas_sampling, machine: titan, devices: [cpu]}\n"
        "  - {family: vmas_dropout, machine: a4000, devices: [1]}\n")
    run(root, "git", "init", "-q")
    run(root, "git", "add", "tuning", "src/config", ".gitignore", "local.env.example", "wandb.py")
    run(root, "git", "-c", "user.name=Test", "-c", "user.email=offline@example.invalid",
        "commit", "-qm", "initial")
    return root


def prepare(repo):
    return cli(repo, "batch", "batch.yaml", "--machine", "titan")


def tree(repo, name="mappo_lbf"):
    only, = (repo / "results-worktrees").glob(name + "-*")
    return only


def test_setup_failure_precedes_checkout(repo):
    (repo / "local.env").unlink()
    assert "WANDB_ENTITY" in cli(repo, "mappo", "lbf", ok=False)
    assert not (repo / "results-worktrees").exists()


def test_rebalance_before_sweep_and_reject_invalid_start(repo):
    prepare(repo)
    original = tree(repo)
    out = cli(repo, "mappo", "lbf", "--machine", "titan", "--devices", "2", "2")
    assert "Device 2: 2 planned agents" in out and tree(repo) == original
    assert "short W&B sweep ID" in cli(repo, "start", "mappo_lbf", "wrong/id", ok=False)
    assert not (repo / "wandb").exists()


def test_workspace_guard_rejects_wrong_assignment(monkeypatch):
    pytest.importorskip("optuna")
    from tuning import wrapper

    spec = plan.resolve("mappo", "lbf").spec
    sample = dict(config.constants(spec), lr=.0003, entropy_coef=.001, q_nstep=10, eps_clip=.2)
    parent = SimpleNamespace(config=sample, project=config.PROJECT, entity="team",
                             sweep_id="wrong", id="one")
    for k, v in dict(TUNING_WORKSPACE="example", TUNING_MACHINE="titan", TUNING_ENTITY="team",
                     TUNING_SWEEP_ID="correct", TUNING_PROTOCOL=sample["tune_id"],
                     TUNING_REVISION=config.revision()).items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValueError, match="assignment"):
        wrapper.execute(parent)


def test_two_worktrees_share_outputs_and_keep_revisions(repo):
    output = prepare(repo)
    assert output.count("python -m wandb sweep") == 2 and "wandb agent" not in output
    assert not (repo / "wandb").exists()
    assert "mappo_vmas_dropout" not in output
    assert len(list((repo / "results-worktrees").iterdir())) == 2
    assert (repo / "results/tuning/setups").read_text() == "setup\n"
    first, second = tree(repo), tree(repo, "mappo_vmas_sampling")
    assert not (first / "local.env").exists()
    before = run(first, "git", "rev-parse", "HEAD")
    run(repo, "git", "-c", "user.name=Test", "-c", "user.email=offline@example.invalid",
        "commit", "--allow-empty", "-qm", "an unrelated change")
    assert run(first, "git", "rev-parse", "HEAD") == before != run(repo, "git", "rev-parse", "HEAD")
    commands = cli(repo, "agents", "mappo_lbf", "abc123")
    assert commands.count("python -m wandb agent") == 2 and "secret-test-only" not in commands
    assert "already assigned" in cli(repo, "agents", "mappo_vmas_sampling", "abc123", ok=False)
    assert "Cannot assign" in cli(repo, "agents", "mappo_lbf", "other", ok=False)
    assert "incomplete" in cli(repo, "clean", "mappo_lbf", ok=False)
    for target, name in ((first, "mappo_lbf"), (second, "mappo_vmas_sampling")):
        assert (target / "results").resolve() == repo / "results"
        (target / "results/sacred").mkdir(exist_ok=True)
        (target / "results/sacred" / name).touch()
        cli(repo, "clean", name, "--incomplete")
        assert (repo / "results/sacred" / name).is_file()
    assert run(repo, "git", "worktree", "list").count("checkout") == 1


def test_refuse_modified_checkout_or_yaml(repo):
    prepare(repo)
    code = tree(repo)
    study = next((repo / "results/tuning/workspaces").glob("mappo_lbf-*"))
    assert "secret-test-only" not in "".join(p.read_text() for p in study.iterdir() if p.is_file())
    (study / "sweep.yaml").write_text("bad: data\n")
    assert "changed" in run(repo, "bash", "-c", 'source "$1" review', "test",
                            code / "tuning/activate.sh", ok=False)
    for relative in ("private.log", "notes.txt", "tuning/config.py"):
        path = code / relative
        path.write_text("preserve me")
        cli(repo, "clean", "mappo_lbf", "--incomplete", ok=False)
        assert path.read_text() == "preserve me"
        if relative != "tuning/config.py":
            path.unlink()


@pytest.mark.skipif(not shutil.which("tmux"), reason="tmux required for session test")
def test_one_command_start_and_busy_cleanup(repo, monkeypatch):
    with tempfile.TemporaryDirectory() as socket_dir:
        monkeypatch.setenv("TMUX_TMPDIR", socket_dir)
        prepare(repo)
        try:
            out = cli(repo, "start", "mappo_lbf", "abc123")
            assert "Opened 2 windows" in out
            for _ in range(80):
                if len(list((repo / "wandb").glob("*"))) == 2:
                    break
                time.sleep(.1)
            assert len(list((repo / "wandb").glob("*"))) == 2
            assert "Already started" in cli(repo, "start", "mappo_lbf", "abc123", ok=False)
            assert "Busy" in cli(repo, "clean", "mappo_lbf", "--incomplete", ok=False)
            assert "already active" in run(repo, "bash", "-c", 'source "$1" agent-1',
                                           "test", tree(repo) / "tuning/activate.sh", ok=False)
        finally:
            (repo / "done").touch()
            subprocess.run(["tmux", "-S", f"{socket_dir}/tmux-{os.getuid()}/default",
                            "kill-session", "-t", "=tune-mappo_lbf"], capture_output=True)


def completed_study(repo, family, sweep):
    """Real journal and scoring. Neither seed does any training."""
    pytest.importorskip("optuna")
    from tuning import best, scoring, storage

    spec = plan.resolve("mappo", family).spec
    fixed = config.constants(spec)
    rev = run(tree(repo, f"mappo_{family}"), "git", "rev-parse", "HEAD").strip()
    study_name = f"epymarl-{sweep}"
    journal_dir = repo / "results/tuning"

    def objective(decide):
        for step, index in enumerate((5, 10, 20), 1):
            points = [dict(index=i, step=i * fixed["test_interval"], value=3.)
                      for i in range(index + 1)]
            data["curves"] = [points, points]
            score = scoring.score_pair(data["curves"], fixed["t_max"], index)
            data["scores"].append(score)
            if index == 20:
                return score["mean_auc"]
            if not decide(step, score["mean_auc"]):
                return None

    params = dict(fixed, entropy_coef=.001, eps_clip=.2, lr=.0003, q_nstep=10)
    for n in range(spec["run_cap"]):
        data = {"scores": []}
        storage.run_trial(study_name=study_name, journal_dir=journal_dir, protocol_id="fixture",
                          metadata=dict(parent_run_id=f"p{n}", revision=rev, params=params),
                          objective=objective, result_data=data)
    trials = storage.read_study(study_name=study_name, journal_dir=journal_dir)
    winner = best.select_winner(spec, trials)
    best.save_best(repo, spec, sweep, winner["metadata"])


def test_auto_cleanup_preserves_data_and_skips_incomplete(repo):
    pytest.importorskip("optuna")
    prepare(repo)
    cli(repo, "agents", "mappo_lbf", "first")
    cli(repo, "agents", "mappo_vmas_sampling", "second")
    completed_study(repo, "lbf", "first")
    results = repo / "results/tuning"
    saved = {f: (results / f).read_bytes() for f in ("best_params.json", "epymarl-first.log")}
    assert "Removed temporary checkout for mappo_lbf" in prepare(repo)
    assert not list((repo / "results-worktrees").glob("mappo_lbf-*"))
    assert tree(repo, "mappo_vmas_sampling").exists()
    assert "Already archived mappo_lbf" in prepare(repo)
    assert not list((repo / "results-worktrees").glob("mappo_lbf-*"))
    assert all((results / f).read_bytes() == data for f, data in saved.items())
    assert len(list(results.glob("workspaces/*/sweep.yaml"))) == 2
    cli(repo, "clean", "--finished", "--incomplete", ok=False)
    assert "Keeping" in cli(repo, "clean", "--finished")
    completed_study(repo, "vmas_sampling", "second")
    cli(repo, "clean", "--finished")
    assert len(run(repo, "git", "worktree", "list").splitlines()) == 1
