import pytest

from stage_gate_tuning_metric import BUDGET, CHECKPOINTS, score_curve
from wandb_sweep_wrapper_multi_seed import validate_stage_gate_scope, fetch_steps_to_target


def curve(value):
    return [(0, value), *[(x, value) for x in CHECKPOINTS], (BUDGET, value)]


def test_late_drops_reduce_score_even_after_first_maximum():
    sustained = curve(10)
    falling = [(x, 10 if x < BUDGET // 2 else 0) for x, _ in sustained]
    assert score_curve(sustained) == 10
    assert score_curve(falling) < score_curve(sustained)


def test_equal_checkpoint_weight_and_no_post_budget_extrapolation():
    rows = [(0, 0), *[(x, float(x // 10000 % 2)) for x in CHECKPOINTS]]
    assert score_curve(rows) == pytest.approx(sum(v for _, v in rows[1:]) / len(CHECKPOINTS))
    with pytest.raises(ValueError, match='within'):
        score_curve(rows[:-1] + [(BUDGET + 1, 5)])


def test_incomplete_and_gappy_curves_rejected():
    with pytest.raises(ValueError, match='within'):
        score_curve([(100_000, 1), (1_000_000, 1)])
    with pytest.raises(ValueError, match='within'):
        score_curve([(0, 0), (BUDGET - 1, 10)])


def test_scope_and_existing_other_environment_time_to_target():
    options = ['--config=maa2c_stage_gate_mmdp', '--env-config=stage_gate_mmdp']
    assert validate_stage_gate_scope(options, ['t_max=1500000'])
    dr_options = ['--config=drmaa2c_gt_stage_gate_mmdp', '--env-config=stage_gate_mmdp']
    assert validate_stage_gate_scope(dr_options, ['t_max=1500000'])
    assert not validate_stage_gate_scope(dr_options, ['t_max=1500000', 'env_args.key=Other-v0'])
    assert not validate_stage_gate_scope(options, ['t_max=1500000', 'env_args.key=Other-v0'])
    assert not validate_stage_gate_scope(['--config=maa2c', '--env-config=other'], ['t_max=1500000'])
    class Run:
        summary = {'test_return_mean': 10}
        def scan_history(self, keys):
            return iter([{'_step': 100, 'test_return_mean': 10}, {'_step': 200, 'test_return_mean': 0}])
    class API:
        def run(self, path):
            return Run()
    assert fetch_steps_to_target(API(), 'entity', 'project', 'run', 10, 1000, max_retries=1) == 100


def test_future_sweep_scans_history_and_other_environment_keeps_summary_metric():
    from pathlib import Path
    import yaml
    from stage_gate_tuning_metric import METRIC
    from wandb_sweep_wrapper_multi_seed import fetch_run_metric, fetch_stage_gate_score

    root = Path(__file__).resolve().parents[1]
    for name in ('maa2c', 'drmaa2c_gt'):
        config = yaml.safe_load((root / f'src/search.config.wandb.{name}_stage_gate_mmdp.yaml').read_text())
        assert config['metric'] == {'name': METRIC, 'goal': 'maximize'}
        assert config['parameters']['test_interval']['value'] == 5000
    other = yaml.safe_load((root / 'src/search.config.wandb.mappo_lbf.yaml').read_text())
    assert other['metric'] == {'name': 'test_return_mean', 'goal': 'maximize'}

    class Run:
        summary = {'test_return_mean': 10}
        def scan_history(self, keys):
            return ({'_step': step, 'test_return_mean': value} for step, value in curve(3))
    class API:
        def run(self, path):
            return Run()
    assert fetch_stage_gate_score(API(), 'e', 'p', 'id', max_retries=1) == 3
    assert fetch_run_metric(API(), 'e', 'p', 'id', 'test_return_mean', max_retries=1) == 10


def test_nearest_uses_observed_values_and_earlier_tie():
    from stage_gate_tuning_metric import select_checkpoints
    rows = [(x + 100, 7) for x in CHECKPOINTS]
    rows.extend([(9900, 2), (10100, 8)])
    selected = select_checkpoints(rows)
    assert selected[0] == {"checkpoint": 10000, "actual_step": 9900, "return": 2}
    assert score_curve(rows) == pytest.approx((2 + 7 * 148) / 149)


def test_same_evaluation_cannot_be_counted_twice():
    rows = [(15000, 10), *[(x, 10) for x in CHECKPOINTS[2:]]]
    with pytest.raises(ValueError, match='reused'):
        score_curve(rows)


@pytest.mark.parametrize("alg", ["maa2c_stage_gate_mmdp", "drmaa2c_gt_stage_gate_mmdp", "learnmaa2c_gt_stage_gate_mmdp"])
def test_tuning_skips_only_optional_diagnostics_and_preserves_explicit_override(alg):
    from wandb_sweep_wrapper_multi_seed import stage_gate_runtime_defaults
    options = [f"--config={alg}", "--env-config=stage_gate_mmdp"]
    original = ["t_max=1500000", "test_interval=5000", "test_nepisode=50"]
    assert stage_gate_runtime_defaults(options, original) == original + ["pg_diagnostics_enabled=False"]
    assert original == ["t_max=1500000", "test_interval=5000", "test_nepisode=50"]
    explicit = original + ["pg_diagnostics_enabled=True"]
    assert stage_gate_runtime_defaults(options, explicit) == explicit
    elsewhere = [f"--config={alg}", "--env-config=other"]
    assert stage_gate_runtime_defaults(elsewhere, original) == original
    override = original + ["env_args.key=Other-v0"]
    assert stage_gate_runtime_defaults(options, override) == override
