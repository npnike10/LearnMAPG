"""Offline checks for learned DAE-MAPPO and its matched MAPPO sweeps."""

import shlex

import pytest
from sacred.arg_parser import get_config_updates

from tuning import config, plan, verify


SWEEPS = config.HERE / "sweeps"
BATCH = config.HERE / "batch.dae_mappo.yaml"
FAMILIES = (
    "lbf", "rware", "vmas_dropout", "vmas_dispersion", "vmas_sampling",
    "jumanji_cleaner_10x10x10a", "pogema_lifelong_random_8", "smax",
)


def test_batch_prepares_each_reviewed_sweep_once():
    batch = config.load(BATCH)
    assert batch["algorithm"] == "dae_mappo" and batch["match"] == "mappo"
    hosts = {row["machine"] for row in batch["sweeps"]}
    jobs = [job for host in hosts for job in plan.batch(BATCH, host)]
    assert sorted(job.name for job in jobs) == sorted(f"dae_mappo_{family}" for family in FAMILIES)
    for job in jobs:
        assert job.devices and job.threads == 1
        assert job.spec == config.load(SWEEPS / f"{job.name}.yaml")
        if job.after:
            assert job.after == "drmappo_" + job.name.removeprefix("dae_mappo_")


@pytest.mark.parametrize("family", FAMILIES)
def test_dae_sweep_matches_mappo(family):
    reference = config.load(SWEEPS / f"mappo_{family}.yaml")
    spec = config.load(SWEEPS / f"dae_mappo_{family}.yaml")
    original, defaults = verify.verify(reference)
    fixed, base = verify.verify(spec)
    verify.compare(original, fixed)
    assert fixed["config"] == fixed["tune_algorithm"] == "dae_mappo"
    assert fixed["tune_family"] == family
    assert fixed["tune_count"] == spec["run_cap"] == reference["run_cap"] == 15
    assert spec["metric"] == reference["metric"] == dict(name="final_mean_auc", goal="maximize")
    # Include inherited task settings and the fixed MAPPO backbone.
    before, after = {**defaults, **original}, {**base, **fixed}
    assert after["learner"] == "dae_mappo"
    assert after["mac"] == "recorded_mappo_mac"
    for key in ("hidden_dim", "use_rnn", "epochs", "standardise_rewards", "standardise_returns",
                "target_update_interval_or_tau", "batch_size", "buffer_size", "action_selector",
                "tune_intervals", "tune_min_fraction", "tune_max_fraction", "tune_reduction_factor"):
        assert after[key] == before[key]
    assert {k: v for k, v in after.items() if k.startswith("env_args.")} == {
        k: v for k, v in before.items() if k.startswith("env_args.")}
    common = {k: v for k, v in reference["parameters"].items() if k not in original}
    search = {k: v for k, v in spec["parameters"].items() if k not in fixed}
    assert search == {**common, "dae_beta": {"distribution": "uniform", "min": 0, "max": 1}}


def test_sampled_beta_and_shared_lr_reach_both_seeds_and_final_commands():
    pytest.importorskip("optuna")
    from tuning.report import final_commands

    spec = config.load(SWEEPS / "dae_mappo_pogema_lifelong_random_8.yaml")
    sample = dict(config.constants(spec), lr=.0002, entropy_coef=.003, eps_clip=.05,
                  q_nstep=5, dae_beta=.8731)
    assert config.check_sample(sample) == spec
    with pytest.raises(ValueError, match="dae_beta"):
        config.check_sample(dict(sample, dae_beta=1.01))
    for seed in (1000, 2000):
        cmd = config.training_command("python", sample, seed)
        assert cmd[2] == "--config=dae_mappo"
        args, _ = get_config_updates(cmd[5:])
        assert "lr_R" not in args
        assert (args["lr"], args["dae_beta"], args["seed"], args["test_seed"]) == (.0002, .8731, seed, 0)
    commands = final_commands(sample, [3000, 4000])
    assert len(commands) == 2
    for seed, cmd in zip((3000, 4000), commands):
        args, _ = get_config_updates(shlex.split(cmd)[6:])
        assert (args["lr"], args["dae_beta"], args["seed"], args["test_seed"]) == (
            .0002, .8731, seed, 1_000_000)


@pytest.mark.parametrize("key,value,error", [
    ("learner", "dae_mappo_gt", "10-episode rollout"),
    ("mac", "basic_mac", "mac"),
    ("action_selector", "multinomial", "action_selector"),
    ("mask_before_softmax", False, "mask_before_softmax"),
    ("agent_output_type", "q", "agent_output_type"),
    ("ground_truth_reward_oracle", "lbf", "reward oracle"),
])
def test_reject_incompatible_dae_training_preset(monkeypatch, key, value, error):
    load = config.load

    def modified(path):
        data = load(path)
        if path == config.TRAIN / "algs/dae_mappo.yaml":
            data[key] = value
        return data

    monkeypatch.setattr(config, "load", modified)
    with pytest.raises(ValueError, match=error):
        config.build("dae_mappo", "lbf", 10_000_000, [1000, 2000], count=15, machine="europa")
