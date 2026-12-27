"""Check the POGEMA presets and Sacred commands without launching a sweep."""

import shlex

import pytest
from sacred.arg_parser import get_config_updates

from tuning import config, verify


def build(n=8):
    family = f"pogema_lifelong_random_{n}"
    return config.build("mappo", family, 1_000_000, [101, 201], machine="omen")


def test_reviewed_europa_sweep(capsys, monkeypatch):
    path = config.HERE / "sweeps/mappo_pogema_lifelong_random_8.yaml"
    spec = config.load(path)
    assert spec == config.build("mappo", "pogema_lifelong_random_8", 10_000_000,
                                [1000, 2000], count=15, machine="europa")[0]
    values, base = verify.verify(spec)
    assert values["batch_size_run"] == base["batch_size"] == base["buffer_size"] == 10
    assert values["test_interval"] == 250_000 and values["test_nepisode"] == 100
    assert values["target_update_interval_or_tau"] == .01
    assert values["use_rnn"] and values["standardise_rewards"] and not base["standardise_returns"]
    assert not any(k.startswith("env_args.") for k in spec["parameters"])
    monkeypatch.setenv("WANDB_PROJECT", config.PROJECT)
    verify.review(path, sweep_id="review123")
    output = capsys.readouterr().out
    agents = [line for line in output.splitlines() if "wandb agent " in line]
    assert len(agents) == 4
    assert all("CUDA_VISIBLE_DEVICES= TUNING_MACHINE=europa " in line and
               "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m wandb agent " in line
               for line in agents)
    assert "src/config/envs/pogema_lifelong_random_8.yaml" in output
    assert "2000000–2000999" in output


@pytest.mark.parametrize("n", [8, 16, 32])
def test_pogema_tuning_preserves_task(n):
    spec, base = build(n)
    values, _ = verify.verify(spec, final_seeds=[301, 401])
    assert values["config"] == "mappo"
    assert values["env-config"] == values["tune_family"] == f"pogema_lifelong_random_{n}"
    assert base["env"] == "pogema"
    assert base["test_seed"] == values["tune_final_test_seed"] == 1_000_000
    assert values["test_seed"] == 0
    assert values["tune_holdout_test_seed"] == 2_000_000
    assert values["tune_holdout_episodes"] == 1000
    assert values["test_nepisode"] == base["test_nepisode"] == 100
    assert values["parallel_backend"] == base["parallel_backend"] == "subprocess"
    assert values["common_reward"] and values["reward_scalarisation"] == "sum"
    assert values["add_value_last_step"] and not values["truncation_as_termination"]
    assert {k.removeprefix("env_args."): v for k, v in base.items() if k.startswith("env_args.")} == {
        "key": f"lifelong-random-21x21-{n}ag", "map_generator": "toolbox_random",
        "size": 21, "density": .2, "num_agents": n, "obs_radius": 5,
        "observation_type": "POMAPF", "on_target": "restart", "collision_system": "soft",
        "time_limit": 256,
    }
    sample = dict(values, lr=.0003, entropy_coef=.001, q_nstep=10, eps_clip=.2)
    assert config.check_sample(sample) == spec
    for seed in (101, 201):
        command = config.training_command("python", sample, seed)
        updates, _ = get_config_updates(command[5:])
        assert (updates["seed"], updates["test_seed"]) == (seed, 0)
        assert "env_args" not in updates and not any(k.startswith("tune_") for k in updates)
    for key in ("test_seed", "tune_final_test_seed", "tune_holdout_test_seed", "tune_holdout_episodes"):
        with pytest.raises(ValueError, match=key):
            verify.compare(values, {**values, key: 3000})


@pytest.mark.parametrize("tuning,final", [(0, 99), (201, 102), (-1, 500), (0, 2**30 - 99)])
def test_evaluation_blocks_must_be_disjoint_and_reserved(monkeypatch, tuning, final):
    set_evaluation_seeds(monkeypatch, tuning, final)
    with pytest.raises(ValueError, match="evaluation seed blocks"):
        build()


@pytest.mark.parametrize("tuning,final", [(1_999_901, 0), (0, 2_000_999)])
def test_holdout_overlap_is_rejected_even_for_one_episode(monkeypatch, tuning, final):
    set_evaluation_seeds(monkeypatch, tuning, final)
    with pytest.raises(ValueError, match="holdout"):
        build()


def test_task_overrides_are_rejected(monkeypatch):
    original = config.load

    def load(path):
        data = original(path)
        if path.parent.name == "environments":
            data["fixed"]["env_args.num_agents"] = 16
        return data

    monkeypatch.setattr(config, "load", load)
    with pytest.raises(ValueError, match="env_args"):
        build()


def set_evaluation_seeds(monkeypatch, tuning, final):
    original = config.load

    def load(path):
        data = original(path)
        if path.name == "pogema_lifelong_random_8.yaml":
            if path.parent.name == "environments":
                data["fixed"]["test_seed"] = tuning
            else:
                data["test_seed"] = final
        return data

    monkeypatch.setattr(config, "load", load)


@pytest.mark.parametrize("tuning,final", [(0, 1_000_000), (300, 200)])
def test_final_command_restores_reviewed_block(monkeypatch, tuning, final):
    pytest.importorskip("optuna")
    from tuning import report

    set_evaluation_seeds(monkeypatch, tuning, final)
    spec, _ = build()
    sample = dict(config.constants(spec), lr=.0003, entropy_coef=.001, q_nstep=10, eps_clip=.2)
    tune = config.training_command("python", sample, 101)
    commands = report.final_commands(sample, [301, 401])
    assert len(commands) == 2 and sample["test_seed"] == tuning
    for seed, command in zip((301, 401), commands):
        tokens = shlex.split(command)
        assert tokens[1:6] == tune[:5]
        updates, _ = get_config_updates(tokens[6:])
        expected, _ = get_config_updates(tune[5:])
        expected.pop("save_model")
        assert updates == {**expected, "test_seed": final, "seed": seed}
