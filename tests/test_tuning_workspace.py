"""Offline workspace lifecycle tests. The disposable repos have a local W&B test double."""

import json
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


def test_batch_preserves_reviewed_sweeps_and_both_training_commands(tmp_path):
    rows, originals = [], {}
    for path in sorted((config.HERE / "sweeps").glob("mappo_*.yaml")):
        if ".example." in path.name:
            continue
        spec = config.load(path)
        values = config.constants(spec)
        rows.append(dict(family=values["tune_family"], machine=values["tune_machine"]))
        originals[spec["name"]] = spec
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(dict(algorithm="mappo", sweeps=rows)))
    for host in {row["machine"] for row in rows}:
        for job in plan.batch(path, host):
            original = originals.pop(job.name)
            assert job.spec == original
            # Reassigning a journal to a different host changes the protocol
            # ID, but must preserve the exact commands sent to both seeds.
            other = "omen" if host != "omen" else "titan"
            moved = plan.resolve("mappo", config.constants(job.spec)["tune_family"], machine=other)
            sample = dict(lr=.0003, entropy_coef=.003, eps_clip=.2, q_nstep=10)
            first, second = [dict(config.constants(s), **sample) for s in (original, moved.spec)]
            for key in ("tune_seed_a", "tune_seed_b"):
                assert (config.training_command("python", first, first[key])
                        == config.training_command("python", second, second[key]))
    assert rows and not originals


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
created = Path(os.environ["FAKE_WANDB_SWEEPS"])
def sweep(sweep, entity, project):
    assert (entity, project) == ("example", "Marginal-Rewards")
    created.mkdir(exist_ok=True)
    sid = "offline" + str(len(list(created.iterdir())) + 1)
    (created / sid).write_text(json.dumps(sweep))
    return sid
class Api:
    def sweep(self, path):
        assert path.startswith("example/Marginal-Rewards/")
        sid = path.split("/")[-1]
        if sid.startswith("offline"):
            self.config = json.loads((created / sid).read_text())
        else:
            self.config = yaml.safe_load(Path(os.environ['CFG']).read_text())
        if path.endswith("/wrong"):
            self.config["run_cap"] = -1
        self.runs = []
        self.state = "RUNNING"
        return self
if __name__ == "__main__":
    spec = yaml.safe_load(Path(os.environ['CFG']).read_text())
    expected = {"mappo_lbf": "abc123", "mappo_vmas_sampling": "xyz456",
                "dae_mappo_lbf": "offline1"}[spec["name"]]
    assert sys.argv[1:] == ["agent", f"example/Marginal-Rewards/{expected}"]
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert os.environ['OMP_NUM_THREADS'] == '1'
    assert os.environ['TUNING_MACHINE'] == 'titan'
    assert os.environ['TUNING_SWEEP_ID'] == expected
    assert os.environ['TUNING_PROTOCOL'] == spec['parameters']['tune_id']['value']
    assert os.environ['WANDB_ENTITY'] == 'example'
    assert os.environ['WANDB_PROJECT'] == 'Marginal-Rewards'
    root = Path(os.environ['WANDB_DIR'])
    assert Path('results').resolve() == root / 'results'
    assert Path.cwd().parent == root / 'results-worktrees'
    (root / 'wandb').mkdir(exist_ok=True)
    (root / 'wandb' / str(os.getpid())).write_text(expected)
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
    for key in ("TUNING_JOURNAL_DIR", "TUNING_BEST_PARAMS", "TUNING_STORAGE_URL"):
        monkeypatch.delenv(key, raising=False)
    root = tmp_path / "main checkout"
    root.mkdir()
    monkeypatch.setenv("FAKE_WANDB_SWEEPS", str(root / "sweeps"))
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


@pytest.fixture
def fake_tmux(repo, monkeypatch):
    """Record window requests without running any of the commands in them."""
    tmux = repo / "tmux"
    tmux.write_text("""#!/bin/sh
cd "$(dirname "$0")" || exit 1
if [ "$1" = list-sessions ]; then cat sessions 2>/dev/null; exit; fi
echo "$@" >> windows
if [ "$1" = new-session ]; then
    while [ "$#" -gt 1 ] && [ "$1" != -s ]; do shift; done
    echo "$2" >> sessions
fi
""")
    tmux.chmod(0o700)
    monkeypatch.setenv("PATH", str(repo) + os.pathsep + os.environ["PATH"])
    return repo / "windows"


def prepare(repo):
    return cli(repo, "batch", "batch.yaml", "--machine", "titan")


def tree(repo, name="mappo_lbf"):
    only, = (repo / "results-worktrees").glob(name + "-*")
    return only


def launch_batch(repo, *args, ok=True):
    return run(repo, sys.executable, "-B", "-m", "tuning.launch_batch",
               "batch.yaml", "--machine", "titan", *args, ok=ok)


def test_batch_review_then_launch_once_per_local_row(repo, fake_tmux):
    output = launch_batch(repo)
    states = repo / "results/tuning/workspaces"
    reviews = list(states.glob("*/review.yaml"))
    assert len(reviews) == 2 and all(str(p) in output for p in reviews)
    assert not fake_tmux.exists() and not (repo / "sweeps").exists()
    launch_batch(repo, "--launch")
    windows = fake_tmux.read_text()
    assert windows.count("new-session") == 2 and windows.count("new-window") == 1
    for name, slots in (("mappo_lbf", 2), ("mappo_vmas_sampling", 1)):
        state = states / tree(repo, name).name
        manifest = config.load(state / "workspace.json")
        sid = manifest["sweep_id"]
        assert manifest["started"] and f"tune-{name}" in windows
        assert windows.count(f"TUNING_SWEEP_ID={sid} python -m wandb agent") == slots
        assert config.load(repo / "sweeps" / sid) == config.load(state / "sweep.yaml")
    launch_batch(repo, "--launch")
    assert fake_tmux.read_text() == windows
    assert len(list((repo / "sweeps").iterdir())) == 2


def test_batch_rejects_changed_review_and_uncertain_creation(repo, fake_tmux):
    launch_batch(repo)
    states = repo / "results/tuning/workspaces"
    first = states / tree(repo).name
    second = states / tree(repo, "mappo_vmas_sampling").name
    review = second / "review.yaml"
    original = review.read_bytes()
    review.write_bytes(original + b"# changed after preparation\n")
    assert "Review changed" in launch_batch(repo, "--launch", ok=False)
    assert not fake_tmux.exists() and not (repo / "sweeps").exists()
    review.write_bytes(original)
    (first / "batch.id").touch()  # Request sent, response lost.
    assert "Unconfirmed creation" in launch_batch(repo, "--launch", ok=False)
    assert not fake_tmux.exists() and not (repo / "sweeps").exists()


def test_batch_after_queues_one_waiter_without_starting_agents(repo, fake_tmux):
    cli(repo, "drmappo", "lbf", "--machine", "titan", "--devices", "cpu")
    cli(repo, "start", "drmappo_lbf", "abc123")
    before = fake_tmux.read_text()
    (repo / "batch.yaml").write_text(
        "algorithm: dae_mappo\nmatch: mappo\nsweeps:\n"
        "  - {family: lbf, machine: titan, devices: [cpu], after: drmappo_lbf}\n")
    assert "tuning.launch_batch" in cli(repo, "batch", "batch.yaml", "--machine", "titan", ok=False)
    launch_batch(repo)
    assert fake_tmux.read_text() == before and not (repo / "sweeps").exists()
    launch_batch(repo, "--launch")
    previous, target = tree(repo, "drmappo_lbf"), tree(repo, "dae_mappo_lbf")
    state = repo / "results/tuning/workspaces" / target.name
    created, = (repo / "sweeps").iterdir()
    assert config.load(created) == config.load(state / "sweep.yaml")
    manifest = config.load(state / "workspace.json")
    assert not manifest["started"] and not manifest["sweep_id"]
    windows = fake_tmux.read_text()
    queued = windows.removeprefix(before)
    assert queued.count("new-session") == 1 and "queue-dae_mappo_lbf" in queued
    assert f"tuning.wait_for_sweep {previous.name} {target.name} {created.name}" in queued
    assert "wandb agent" not in queued
    assert "tuning.launch_batch" in cli(repo, "start", "dae_mappo_lbf", created.name, ok=False)
    assert f"pending {created.name}" in cli(repo, "status")
    launch_batch(repo, "--launch")
    assert fake_tmux.read_text() == windows
    assert list((repo / "sweeps").iterdir()) == [created]


def test_setup_failure_precedes_checkout(repo):
    (repo / "local.env").unlink()
    assert "WANDB_ENTITY" in cli(repo, "mappo", "lbf", ok=False)
    assert not (repo / "results-worktrees").exists()


def test_rebalance_before_sweep_and_reject_invalid_start(repo):
    output = prepare(repo)
    original = tree(repo)
    state = repo / "results/tuning/workspaces" / original.name
    path = state / "review.yaml"
    assert str(path) in output and "review.txt" not in output
    assert not (state / "review.txt").exists()
    before = (state / "sweep.yaml").read_bytes()
    review = config.load(path)
    assert review["machine"]["devices"] == ["cpu", "cpu"]
    assert review["machine"]["concurrent_agents"] == 2
    assert review["machine"]["concurrent_seed_processes"] == 4
    assert review["provenance"]["revision"] == run(original, "git", "rev-parse", "HEAD").strip()
    out = cli(repo, "mappo", "lbf", "--machine", "titan", "--devices", "2", "2")
    assert "Device 2: 2 planned agents" in out and tree(repo) == original
    assert config.load(path)["machine"]["devices"] == [2, 2]
    assert (state / "sweep.yaml").read_bytes() == before
    assert "short W&B sweep ID" in cli(repo, "start", "mappo_lbf", "wrong/id", ok=False)
    assert not (repo / "wandb").exists()


def test_failed_preflight_allows_retry_and_recovery_only_reads(repo, fake_tmux):
    (repo / "torch.py").write_text(
        'import os\nclass cuda:\n    def is_available(): return os.environ["CUDA_VISIBLE_DEVICES"] == "0"\n')
    run(repo, "git", "add", "torch.py")
    run(repo, "git", "-c", "user.name=Test", "-c", "user.email=offline@example.invalid",
        "commit", "-qm", "simulate one visible device")
    args = ["mappo", "lbf", "--machine", "titan", "--devices", "0"]
    cli(repo, *args, "1")
    state = repo / "results/tuning/workspaces" / tree(repo).name
    before = (state / "workspace.json").read_bytes()
    assert "Use start" in cli(repo, "agents", "mappo_lbf", "typo", ok=False)
    assert "different reviewed" in cli(repo, "start", "mappo_lbf", "wrong", ok=False)
    assert "Selected GPU unavailable" in cli(repo, "start", "mappo_lbf", "abc123", ok=False)
    assert not fake_tmux.exists() and (state / "workspace.json").read_bytes() == before
    assert all("abc123" not in p.read_text() for p in state.glob("*.env"))
    cli(repo, *args)
    cli(repo, "start", "mappo_lbf", "abc123")
    assert len(fake_tmux.read_text().splitlines()) == 1
    manifest = json.loads((state / "workspace.json").read_text())
    assert manifest["started"] and manifest["sweep_id"] == "abc123" and manifest["devices"] == [0]
    original = {p: p.stat().st_mtime_ns for p in state.iterdir()}
    assert "Cannot assign" in cli(repo, "agents", "mappo_lbf", "typo", ok=False)
    out = cli(repo, "agents", "mappo_lbf", "abc123")
    assert out.count("TUNING_SWEEP_ID=abc123 python -m wandb agent") == 1
    assert original == {p: p.stat().st_mtime_ns for p in state.iterdir()}


def test_distributed_preflight_precedes_assignment(repo, fake_tmux):
    pytest.importorskip("psycopg")
    pytest.importorskip("optuna")
    spec, _ = config.build("mappo", "lbf", 10_000_000, [1000, 2000], count=15)
    (repo / "shared.yaml").write_text(yaml.safe_dump(spec))
    cli(repo, "mappo", "lbf", "--config", "shared.yaml", "--machine", "titan", "--devices", "cpu")
    state = repo / "results/tuning/workspaces" / tree(repo).name
    allocation = config.load(state / "review.yaml")["machine"]
    assert allocation["name"] == "titan" and allocation["storage"] == "postgresql"
    assert allocation["devices"] == ["cpu"]
    assert "TUNING_STORAGE_URL" in cli(repo, "start", "mappo_lbf", "abc123", ok=False)
    assert not json.loads((state / "workspace.json").read_text())["sweep_id"]
    assert not fake_tmux.exists() and not (repo / "wandb").exists()


def test_distributed_agent_rechecks_own_terminal(repo, fake_tmux, monkeypatch):
    url = os.getenv("TUNING_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("TUNING_TEST_POSTGRES_URL is unset")
    spec, _ = config.build("mappo", "lbf", 10_000_000, [1000, 2000], count=15)
    (repo / "shared.yaml").write_text(yaml.safe_dump(spec))
    monkeypatch.setenv("TUNING_STORAGE_URL", url)
    cli(repo, "mappo", "lbf", "--config", "shared.yaml", "--machine", "titan", "--devices", "cpu")
    cli(repo, "start", "mappo_lbf", "abc123")
    assert "--storage-only &&" in fake_tmux.read_text()
    out = cli(repo, "agents", "mappo_lbf", "abc123")
    command, = [s for s in out.splitlines() if "wandb agent" in s]
    monkeypatch.delenv("TUNING_STORAGE_URL")
    assert "TUNING_STORAGE_URL" in run(repo, "bash", "-c", command, ok=False)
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


def test_two_worktrees_share_outputs_and_keep_revisions(repo, fake_tmux):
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
    cli(repo, "start", "mappo_lbf", "abc123")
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
def test_two_concurrent_sweeps_and_busy_cleanup(repo, monkeypatch):
    with tempfile.TemporaryDirectory() as socket_dir:
        monkeypatch.setenv("TMUX_TMPDIR", socket_dir)
        prepare(repo)
        try:
            out = cli(repo, "start", "mappo_lbf", "abc123")
            assert "Opened 2 windows" in out
            cli(repo, "start", "mappo_vmas_sampling", "xyz456")
            for _ in range(80):
                if len(list((repo / "wandb").glob("*"))) == 3:
                    break
                time.sleep(.1)
            assert sorted(p.read_text() for p in (repo / "wandb").glob("*")) == [
                "abc123", "abc123", "xyz456"]
            assert "Already started" in cli(repo, "start", "mappo_lbf", "abc123", ok=False)
            assert "Busy" in cli(repo, "clean", "mappo_lbf", "--incomplete", ok=False)
            assert "already active" in run(repo, "bash", "-c", 'source "$1" agent-1',
                                           "test", tree(repo) / "tuning/activate.sh", ok=False)
        finally:
            (repo / "done").touch()
            for name in ("mappo_lbf", "mappo_vmas_sampling"):
                subprocess.run(["tmux", "-S", f"{socket_dir}/tmux-{os.getuid()}/default",
                                "kill-session", "-t", f"=tune-{name}"], capture_output=True)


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


@pytest.mark.skipif(not shutil.which("tmux"), reason="tmux required for session test")
def test_completed_journal_hands_over_through_real_tmux(repo, monkeypatch):
    """Exercise the full path in a private server with a local W&B test double."""
    pytest.importorskip("optuna")
    with tempfile.TemporaryDirectory() as socket_dir:
        monkeypatch.setenv("TMUX_TMPDIR", socket_dir)
        try:
            cli(repo, "mappo", "lbf", "--machine", "titan", "--devices", "cpu")
            cli(repo, "start", "mappo_lbf", "abc123")
            completed_study(repo, "lbf", "abc123")
            (repo / "done").touch()
            for _ in range(80):
                if subprocess.run(["tmux", "has-session", "-t", "=tune-mappo_lbf"],
                                  capture_output=True).returncode != 0:
                    break
                time.sleep(.1)
            (repo / "batch.yaml").write_text(
                "algorithm: dae_mappo\nmatch: mappo\nsweeps:\n"
                "  - {family: lbf, machine: titan, devices: [cpu], after: mappo_lbf}\n")
            launch_batch(repo)
            launch_batch(repo, "--launch")
            directory = repo / "results/tuning/workspaces" / tree(repo, "dae_mappo_lbf").name
            for _ in range(140):
                if len(list((repo / "wandb").glob("*"))) == 2:
                    break
                time.sleep(.1)
            assert sorted(p.read_text() for p in (repo / "wandb").glob("*")) == [
                "abc123", "offline1"], (directory / "queue.log").read_text()
            assert config.load(directory / "workspace.json")["started"]
            launch_batch(repo, "--launch")
            assert len(list((repo / "sweeps").iterdir())) == 1
        finally:
            subprocess.run(["tmux", "-S", f"{socket_dir}/tmux-{os.getuid()}/default",
                            "kill-server"], capture_output=True)


def test_auto_cleanup_preserves_data_and_skips_incomplete(repo, fake_tmux):
    pytest.importorskip("optuna")
    prepare(repo)
    cli(repo, "start", "mappo_lbf", "first")
    cli(repo, "start", "mappo_vmas_sampling", "second")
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


def test_only_explicit_audited_retune_replaces_winner(repo):
    pytest.importorskip("optuna")
    prepare(repo)
    completed_study(repo, "lbf", "original")
    path = repo / "results/tuning/best_params.json"
    first = path.read_bytes()
    completed_study(repo, "lbf", "retune")
    report = [sys.executable, "-B", "-m", "tuning.report", "tuning/sweeps/mappo_lbf.yaml"]
    run(repo, *report, "retune")
    run(repo, *report, "missing", "--replace-best", ok=False)
    assert path.read_bytes() == first
    run(repo, *report, "retune", "--replace-best")
    run(repo, *report, "original")
    assert json.loads(path.read_text())["mappo"]["lbf"]["sweep_id"] == "retune"
