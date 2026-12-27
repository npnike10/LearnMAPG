"""Offline review of the actual sweep presets, CLI output and training arguments."""

import shlex
import sys

import pytest
import yaml
from sacred.arg_parser import get_config_updates

from tuning import config, prepare, verify


def build(family="lbf", *, horizon=1_000_000, seeds=(101, 201), count=None, machine="omen"):
    return config.build("mappo", family, horizon, seeds, count=count, machine=machine)


@pytest.mark.parametrize("family,task,limit,backend", [
    ("lbf", "lbforaging:Foraging-15x15-3p-5f-v3", 50, "subprocess"),
    ("rware", "rware:rware-tiny-4ag-v2", 500, "subprocess"),
    ("vmas", "vmas-dropout", 100, "vmas"),
])
def test_resolved_mappo_sweep_and_sacred_arguments(family, task, limit, backend):
    spec, base = build(family)
    fixed = config.constants(spec)
    assert spec["project"] == fixed["wandb_project"] == "Marginal-Rewards"
    assert spec["method"] == "random" and "early_terminate" not in spec
    assert spec["metric"] == {"name": "final_mean_auc", "goal": "maximize"}
    assert spec["run_cap"] == fixed["tune_count"] == 10
    assert fixed["tune_backend"] == "journal" and fixed["tune_machine"] == "omen"
    assert (fixed["tune_min_fraction"], fixed["tune_max_fraction"],
            fixed["tune_reduction_factor"]) == (.125, .5, 2)
    assert base["hidden_dim"] == (64 if family == "lbf" else 128)
    assert base["target_update_interval_or_tau"] == (200 if family == "vmas" else .01)
    search = {k: v for k, v in spec["parameters"].items() if k not in fixed}
    assert search == {
        "lr": {"distribution": "log_uniform_values", "min": .0001, "max": .001},
        "entropy_coef": {"distribution": "log_uniform_values", "min": .001, "max": .01},
        "q_nstep": {"values": [5, 10]},
        "eps_clip": {"values": [.05, .2]},
    }
    sample = dict(fixed, lr=.0001, entropy_coef=.01, q_nstep=10, eps_clip=.05)
    assert config.check_sample(sample) == spec
    command = config.training_command(sys.executable, sample, 201)
    assert command[:5] == [sys.executable, "src/main.py", f"--config=mappo_{family}",
                           "--env-config=gymma", "with"]
    # Parse exactly the Sacred portion of the CLI without importing src/main.py.
    updates, named = get_config_updates(command[5:])
    assert not named
    assert not any(k.startswith("tune_") for k in updates)
    assert updates["env_args"] == {"key": task, "time_limit": limit}
    assert updates["seed"] == 201 and updates["parallel_backend"] == backend
    assert updates["use_rnn"] is True
    assert updates["standardise_rewards"] is True
    assert updates["wandb_project"] == "Marginal-Rewards" and updates["use_wandb"] is True
    assert updates["test_initial"] is True and updates["test_final"] is True
    assert updates["truncation_as_termination"] is False and updates["add_value_last_step"] is True
    assert (updates["t_max"], updates["test_interval"]) == (1_000_000, 25_000)
    assert (updates["test_nepisode"], updates["batch_size_run"]) == (100, 10)
    assert (updates["hidden_dim"], updates["target_update_interval_or_tau"], updates["epochs"]) == (
        128, .01, 4)
    assert {k: updates[k] for k in search} == {k: sample[k] for k in search}


def test_reviewed_lbf_sweep_and_short_check():
    production = config.load(config.HERE / "sweeps/mappo_lbf.yaml")
    values, base = verify.verify(production)
    assert values["tune_machine"] == "titan" and values["tune_backend"] == "journal"
    assert (values["tune_seed_a"], values["tune_seed_b"]) == (1000, 2000)
    assert (values["t_max"], values["test_interval"]) == (10_000_000, 250_000)
    assert production["run_cap"] == values["tune_count"] == 15
    assert values["use_rnn"] is True and values["standardise_rewards"] is True
    assert values["target_update_interval_or_tau"] == .01
    assert base["standardise_returns"] is False
    smoke, _ = build(machine="titan", horizon=20_000, seeds=(91000, 92000))
    short, _ = verify.verify(smoke, [values["tune_seed_a"], values["tune_seed_b"]])
    assert short["test_interval"] == 500
    assert smoke["run_cap"] == short["tune_count"] == 10
    assert {k for k in values if values[k] != short[k]} == {
        "tune_seed_a", "tune_seed_b", "tune_count", "t_max", "test_interval", "tune_id"
    }


def test_reviewed_rware_sweep():
    spec = config.load(config.HERE / "sweeps/mappo_rware.yaml")
    values, base = verify.verify(spec)
    assert spec == build("rware", horizon=40_000_000, seeds=(1000, 2000),
                         machine="a4000", count=15)[0]
    assert values["tune_backend"] == "journal"
    assert values["test_interval"] == 1_000_000
    assert values["use_rnn"] and values["standardise_rewards"]
    assert not base["standardise_returns"]
    assert values["common_reward"] and values["reward_scalarisation"] == "sum"


@pytest.mark.parametrize("family,machine,options", [
    ("vmas_dropout", "a4000", {"energy_coeff": .001, "start_same_point": False}),
    ("vmas_dispersion", "a4000", {"n_food": 4, "share_reward": False, "penalise_by_time": False}),
    ("vmas_sampling", "titan", {"n_gaussians": 3, "grid_spacing": .05, "shared_rew": True}),
])
def test_reviewed_vmas_sweeps(family, machine, options):
    path = config.HERE / "sweeps" / f"mappo_{family}.yaml"
    spec = config.load(path)
    values, base = verify.verify(spec)
    assert spec == build(family, horizon=5_000_000, seeds=(1000, 2000),
                         machine=machine, count=15)[0]
    assert values["env-config"] == family and base["env"] == "gymma"
    assert values["test_interval"] == 125_000 and values["parallel_backend"] == "vmas"
    assert values["common_reward"] and values["reward_scalarisation"] == "sum"
    assert values["use_rnn"] and values["standardise_rewards"]
    assert not base["standardise_returns"]
    # Sacred rejects undeclared env_args even when the simulator supports them.
    args = dict(key=family.replace("_", "-"), n_agents=4, time_limit=100, **options)
    assert all(f"env_args.{k}" in base for k in args)
    if family == "vmas_sampling":
        assert all(base[f"env_args.{k}"] == v for k, v in args.items())
    command = config.training_command("python", values, 1000)
    updates, _ = get_config_updates(command[5:])
    assert updates["env_args"] == args


def test_reviewed_cleaner_sweep():
    family = "jumanji_cleaner_10x10x10a"
    spec = config.load(config.HERE / "sweeps" / f"mappo_{family}.yaml")
    assert spec == build(family, horizon=20_000_000, seeds=(1000, 2000),
                         machine="titan", count=15)[0]
    values, base = verify.verify(spec)
    assert values["config"] == "mappo" and values["env-config"] == family
    assert base["env"] == base["parallel_backend"] == values["parallel_backend"] == "jumanji"
    assert {k.removeprefix("env_args."): v for k, v in base.items() if k.startswith("env_args.")} == {
        "key": "Cleaner-v0", "size": 10, "num_agents": 10, "time_limit": 100,
        "penalty_per_timestep": .5,
    }
    assert values["batch_size_run"] == base["batch_size"] == base["buffer_size"] == 10
    assert values["test_interval"] == 500_000 and values["test_nepisode"] == 100
    assert values["use_rnn"] and values["standardise_rewards"] and not base["standardise_returns"]
    assert values["common_reward"] and "test_seed" not in base
    assert "test_seed" not in values and "tune_final_test_seed" not in values
    sample = dict(values, lr=.0003, entropy_coef=.001, q_nstep=10, eps_clip=.2)
    assert config.check_sample(sample) == spec
    command = config.training_command("python", sample, 1000)
    updates, _ = get_config_updates(command[5:])
    assert command[3] == f"--env-config={family}"
    assert "env_args" not in updates and "test_seed" not in updates
    assert updates["t_max"] == 20_000_000 and updates["target_update_interval_or_tau"] == .01


@pytest.mark.parametrize("key,value,reason", [
    ("parallel_backend", "subprocess", "parallel_backend"),
    ("env_args.num_agents", 3, "env_args"),
    ("test_seed", 0, "test_seed"),
])
def test_cleaner_rejects_incompatible_settings(monkeypatch, key, value, reason):
    original = config.load

    def changed(path):
        data = original(path)
        if path.parent.name == "environments" and key != "test_seed":
            data["fixed"][key] = value
        elif path.parent.name == "envs" and key == "test_seed":
            data[key] = value
        return data

    monkeypatch.setattr(config, "load", changed)
    with pytest.raises(ValueError, match=reason):
        build("jumanji_cleaner_10x10x10a")


@pytest.mark.parametrize("family,machine,devices", [
    ("rware", "a4000", [0, 1, 2, 3]),
    ("vmas_dropout", "a4000", [0, 1]),
    ("vmas_dispersion", "a4000", [2, 3]),
    ("vmas_sampling", "titan", [0, 1, 2]),
    ("jumanji_cleaner_10x10x10a", "titan", [0, 1, 2]),
])
def test_gpu_agent_commands(family, machine, devices, capsys, monkeypatch):
    path = config.HERE / "sweeps" / f"mappo_{family}.yaml"
    monkeypatch.setenv("WANDB_PROJECT", config.PROJECT)
    verify.review(path, sweep_id="review123")
    output = capsys.readouterr().out
    if family == "jumanji_cleaner_10x10x10a":
        assert "fresh mazes and one native team reward" in output
        assert "Fixed evaluation seeds" not in output
    agents = [line for line in output.splitlines() if "wandb agent " in line]
    assert len(agents) == len(devices)
    for device, agent in zip(devices, agents):
        assert f"CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={device} " in agent
        assert "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1" in agent
        assert f"TUNING_MACHINE={machine} " in agent and "/Marginal-Rewards/review123" in agent


@pytest.mark.parametrize("seeds,final", [
    ([1], []), ([1, 2, 3], []), ([True, 20], []), ([-1, 20], []), ([1, 2**32 - 9], []),
    ([20, 11], []), ([1, 11], [20]), ([1, 11], [21, 30]), ([1, 11], [1]),
])
def test_seed_count_type_range_and_derived_worker_overlap(seeds, final):
    with pytest.raises(ValueError):
        config.check_seeds(seeds, final)


def test_adjacent_seed_blocks_are_valid_even_in_reverse_order():
    config.check_seeds([10, 0], [2**32 - 10, 20])


@pytest.mark.parametrize("overrides", [
    {"family": "../lbf"}, {"horizon": 0}, {"horizon": 1_000_001},
    {"horizon": 19_960},  # T/40 is smaller than a possible LBF rollout.
    {"count": 9}, {"count": 10.0}, {"machine": "missing"},
])
def test_invalid_build_inputs(overrides):
    with pytest.raises(ValueError):
        build(**overrides)


@pytest.mark.parametrize("key,distribution", [
    ("hidden_dim", {"values": [64, 128]}), ("seed", {"values": [1, 2]}),
    ("unknown_field", {"values": [1, 2]}), ("batch_size", {"values": [5, 10]}),
    ("lr", {"distribution": "log_uniform_values", "min": 0, "max": .001}),
    ("lr", {"distribution": "uniform", "min": 3, "max": 1}),
    ("lr", {"distribution": "log_uniform", "min": .0001, "max": .001}),
    ("eps_clip", {"values": [.05, .05]}),
])
def test_bad_preset_distribution_or_key(monkeypatch, key, distribution):
    load = config.load

    def changed(path):
        data = load(path)
        if path.name == "mappo.yaml":
            data["search"][key] = distribution
        return data

    monkeypatch.setattr(config, "load", changed)
    with pytest.raises(ValueError):
        build()


@pytest.mark.parametrize("change", [
    {"lr": .00009}, {"entropy_coef": float("nan")}, {"q_nstep": 5.0}, {"eps_clip": .1},
    {"tune_id": "stale"}, {"seed": 1}, {"hidden_dim": 64}, {"tune_backend": "postgresql"},
])
def test_reject_out_of_protocol_samples(change):
    fixed = config.constants(build()[0])
    sample = dict(fixed, lr=.001, entropy_coef=.001, q_nstep=5, eps_clip=.2)
    with pytest.raises(ValueError):
        config.check_sample({**sample, **change})


def test_review_validates_whole_yaml_and_family_conditions():
    spec, base = build()
    first, restored = verify.verify(yaml.safe_load(yaml.safe_dump(spec)))
    assert restored == base
    verify.compare(first, config.constants(build(machine=None)[0]))
    for change in ({"tune_count": 15}, {"t_max": 800_000}, {"tune_seed_b": 301},
                   {"env_args.time_limit": 100}, {"env_args.key": "other-task"}):
        with pytest.raises(ValueError):
            verify.compare(first, {**first, **change})
    spec["parameters"]["lr"]["max"] = .01
    with pytest.raises(ValueError):
        verify.verify(spec)


@pytest.mark.parametrize("distributed", [False, True])
def test_prepare_and_review_only_print_manual_commands(tmp_path, monkeypatch, capsys, distributed):
    monkeypatch.setenv("WANDB_ENTITY", "example")
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    monkeypatch.setattr(verify, "revision", lambda: "test-commit")
    monkeypatch.setattr(config.subprocess, "Popen", lambda *a, **kw: pytest.fail("Unexpected launch"))
    path = tmp_path / "review me.yaml"
    mode = ["--distributed"] if distributed else ["--machine", "titan"]
    args = ["prepare", "mappo", "vmas", "--seeds", "101", "201", "--count", "15",
            "--output", str(path), "--horizon", "1000000", *mode]
    monkeypatch.setattr(sys, "argv", args)
    prepare.main()
    spec = config.load(path)
    assert spec == build("vmas", count=15, machine=None if distributed else "titan")[0]
    assert spec["run_cap"] == 15
    monkeypatch.setattr(sys, "argv", ["verify", str(path), "--final-seeds", "301", "401"])
    verify.main()
    report = capsys.readouterr().out
    assert "test-commit" in report and "125000" in report and "500000" in report
    assert "target_update_interval_or_tau=0.01 (was 200)" in report
    assert "python -m wandb sweep " in report and shlex.quote(str(path)) in report
    assert ("TUNING_STORAGE_URL" in report) is distributed
    verify.review(path, sweep_id="abc123")
    agents = capsys.readouterr().out
    assert "wandb sweep " not in agents
    counts = {"titan": 3}
    if distributed:
        counts.update(omen=1, a4000=1, europa=1)
    assert agents.count("python -m wandb agent ") == sum(counts.values())
    for name, count in counts.items():
        assert agents.count(f"TUNING_MACHINE={name} ") == count
    assert "/Marginal-Rewards/abc123" in agents
    with pytest.raises(ValueError):
        verify.review(path, final_seeds=[108])
    with pytest.raises(ValueError):
        verify.review(path, sweep_id="other/project/id")
    monkeypatch.setenv("WANDB_PROJECT", "wrong-project")
    with pytest.raises(ValueError, match="WANDB_PROJECT"):
        verify.review(path)
    monkeypatch.setattr(sys, "argv", [*args, "--count", "10"])
    with pytest.raises(SystemExit) as error:
        prepare.main()
    assert error.value.code == 2 and config.load(path) == spec
