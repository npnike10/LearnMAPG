"""The workspace review describes the verified sweep without changing launch inputs."""

import pytest
import yaml

from tuning import config, review, verify


@pytest.mark.parametrize("path", sorted((config.HERE / "sweeps").glob("*.yaml")), ids=lambda p: p.stem)
def test_review_matches_resolved_sweep(path, monkeypatch):
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    monkeypatch.setenv("TUNING_STORAGE_URL", "postgresql://private-url")
    monkeypatch.setenv("WANDB_API_KEY", "private-key")
    spec = config.load(path)
    values, base = verify.verify(spec)
    effective = {**base, **config.train_settings(values)}
    text = review.render(path, machine=values["tune_machine"], devices=[None], threads=2)
    assert "private-url" not in text and "private-key" not in text
    data = yaml.safe_load(text)
    assert data["provenance"]["protocol_id"] == values["tune_id"]
    assert data["protocol"]["configurations"] == spec["run_cap"]
    assert data["protocol"]["training_seeds"] == [values["tune_seed_a"], values["tune_seed_b"]]
    assert data["machine"]["threads_per_seed"] == 2
    assert data["machine"]["devices"] == ["inherit"]
    assert data["environment"]["env_args"] == {
        k.removeprefix("env_args."): v for k, v in effective.items() if k.startswith("env_args.")}
    assert data["algorithm"]["learner"] == base["learner"]
    assert data["algorithm"]["fixed"]["target_update_interval_or_tau"] == .01
    assert data["search"] == {k: v for k, v in spec["parameters"].items() if k not in values}
    assert data["evaluation"]["test_interval"] == values["t_max"] // 40
    assert data["pruning"]["pruning_steps"] == [values["t_max"] // 8, values["t_max"] // 4]
    assert data["pruning"]["selection_step"] == values["t_max"] // 2
    assert "test_return_mean" in data["pruning"]["score"]
    assert data["overrides"]["save_model"] == {"default": True, "used": False}
    assert data["inherited_defaults"]["gamma"] == base["gamma"]
    assert not set(data["inherited_defaults"]).intersection(spec["parameters"])
    if "test_seed" in values:
        assert data["evaluation"]["tuning_test_seeds"] == dict(first=0, last=99)
        assert data["evaluation"]["final_test_seeds"] == dict(first=1_000_000, last=1_000_099)
        assert data["evaluation"]["reserved_test_seeds"] == dict(first=2_000_000, last=2_000_999)
    if base["env"] == "smax":
        assert data["evaluation"]["win_rate_log"] == "test_battle_won_mean"


def test_review_rejects_edited_sweep(tmp_path):
    spec = config.load(config.HERE / "sweeps/drmappo_vmas_dropout.yaml")
    spec["parameters"]["lr_R"]["max"] = .1
    path = tmp_path / "sweep.yaml"
    path.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match="Sweep differs"):
        review.render(path, machine="omen", devices=["cpu"], threads=1)
