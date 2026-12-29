"""Check the reviewed learned DRMAPPO batch offline against its MAPPO references."""

from copy import deepcopy
import shlex
from types import SimpleNamespace

import pytest
from sacred.arg_parser import get_config_updates

from tuning import check_assignment, config, plan, verify


SWEEPS = config.HERE / "sweeps"
BATCH = config.HERE / "batch.drmappo.yaml"


@pytest.mark.parametrize("host,devices", [
    ("titan", {"rware": ["cpu"] * 5, "jumanji_cleaner_10x10x10a": [0, 1, 2],
               "vmas_sampling": ["cpu"] * 2}),
    ("europa", {"pogema_lifelong_random_8": ["cpu"] * 3, "smax": ["cpu"] * 2, "lbf": [0]}),
    ("omen", {"vmas_dropout": ["cpu"], "vmas_dispersion": ["cpu"]}),
])
def test_matched_batch(host, devices):
    jobs = plan.batch(BATCH, host)
    assert {job.name: job.devices for job in jobs} == {
        f"drmappo_{family}": slots for family, slots in devices.items()}
    for job in jobs:
        assert job.threads == 1
        assert job.spec == config.load(SWEEPS / f"{job.name}.yaml")
        fixed, base = verify.verify(job.spec)
        assert fixed["config"] == fixed["tune_algorithm"] == "drmappo"
        assert fixed["tune_machine"] == host and fixed["tune_backend"] == "journal"
        assert base["learner"] == "drmappo_learner"
        assert fixed["rewards_type"] == "dr_reinforceR_centralized_reward"
        assert fixed["reward_baseline_fn"] == "au" and fixed["grad_norm_"] == 1.
        reference = config.load(SWEEPS / f"mappo_{fixed['tune_family']}.yaml")
        original, defaults = verify.verify(reference)
        verify.compare(original, fixed)
        assert job.spec["run_cap"] == 15
        assert job.spec["metric"] == reference["metric"] == dict(name="final_mean_auc", goal="maximize")
        # Compare resolved settings, including any inherited task arguments.
        before, after = {**defaults, **original}, {**base, **fixed}
        for key in ("hidden_dim", "use_rnn", "standardise_rewards", "standardise_returns",
                    "epochs", "target_update_interval_or_tau", "batch_size", "buffer_size"):
            assert before[key] == after[key]
        assert {k: v for k, v in before.items() if k.startswith("env_args.")} == {
            k: v for k, v in after.items() if k.startswith("env_args.")}
        common = {k: v for k, v in reference["parameters"].items() if k not in original}
        search = {k: v for k, v in job.spec["parameters"].items() if k not in fixed}
        assert search == {**common, "lr_R": dict(distribution="log_uniform_values", min=.0001, max=.005)}


@pytest.mark.parametrize("path", sorted(SWEEPS.glob("drmappo_*.yaml")), ids=lambda path: path.stem)
def test_wandb_integral_float_roundtrip(path):
    spec = config.load(path)
    remote = deepcopy(spec)
    remote["parameters"]["grad_norm_"]["value"] = 1  # W&B serialized the reviewed 1.0.
    check_assignment.check(SimpleNamespace(config=remote, state="PENDING"), spec)
    sample = dict(config.constants(remote), lr=.0002, lr_R=.0025, entropy_coef=.004, q_nstep=5, eps_clip=.2)
    assert config.canonical(config.check_sample(sample)) == config.canonical(spec)
    # The reviewed file and its identity are still checked exactly.
    with pytest.raises(ValueError, match="Sweep differs"):
        verify.verify(remote)


@pytest.mark.parametrize("key,value", [
    ("grad_norm_", True), ("grad_norm_", "1"), ("grad_norm_", 2), ("grad_norm_", 1.0000001),
    ("test_initial", 1), ("batch_size_run", 10.0), ("tune_id", "stale"),
])
def test_reject_other_wandb_changes(key, value):
    spec = config.load(SWEEPS / "drmappo_vmas_dropout.yaml")
    remote = deepcopy(spec)
    remote["parameters"][key]["value"] = value
    with pytest.raises(ValueError, match=key):
        check_assignment.check(SimpleNamespace(config=remote, state="PENDING"), spec)
    sample = dict(config.constants(remote), lr=.0002, lr_R=.0025, entropy_coef=.004, q_nstep=5, eps_clip=.2)
    with pytest.raises(ValueError, match=key):
        config.check_sample(sample)


@pytest.mark.parametrize("key,change", [
    ("grad_norm_", {"value": 1, "values": [1, 2]}),
    ("lr_R", {"distribution": "log_uniform_values", "min": .0001, "max": .01}),
    ("q_nstep", {"values": [5.0, 10]}),
])
def test_reject_altered_parameter_definitions(key, change):
    spec = config.load(SWEEPS / "drmappo_vmas_dropout.yaml")
    remote = deepcopy(spec)
    remote["parameters"][key] = change
    with pytest.raises(ValueError, match=key):
        check_assignment.check(SimpleNamespace(config=remote, state="PENDING"), spec)


def test_reward_rate_survives_both_seeds_and_final_commands():
    pytest.importorskip("optuna")
    from tuning.report import final_commands

    spec = config.load(SWEEPS / "drmappo_pogema_lifelong_random_8.yaml")
    sample = dict(config.constants(spec), lr=.0002, lr_R=.0025, entropy_coef=.004, q_nstep=5, eps_clip=.2)
    assert config.check_sample(sample) == spec
    with pytest.raises(ValueError, match="lr_R"):
        config.check_sample(dict(sample, lr_R=.01))
    for seed in (1000, 2000):
        cmd = config.training_command("python", sample, seed)
        assert cmd[2] == "--config=drmappo"
        args, _ = get_config_updates(cmd[5:])
        assert (args["lr"], args["lr_R"], args["seed"], args["test_seed"]) == (.0002, .0025, seed, 0)
    for cmd in final_commands(sample, [3000, 4000]):
        args, _ = get_config_updates(shlex.split(cmd)[6:])
        assert (args["lr"], args["lr_R"], args["test_seed"]) == (.0002, .0025, 1_000_000)


@pytest.mark.parametrize("key,value", [("learner", "drmappo_gt"), ("batch_size", 5), ("buffer_size", 20)])
def test_wrong_learner_or_rollout_rejected(monkeypatch, key, value):
    load = config.load

    def modified(path):
        data = load(path)
        if path == config.TRAIN / "algs/drmappo.yaml":
            data[key] = value
        return data

    monkeypatch.setattr(config, "load", modified)
    with pytest.raises(ValueError, match="DRMAPPO updates"):
        config.build("drmappo", "lbf", 10_000_000, [1000, 2000], count=15, machine="europa")
