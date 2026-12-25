import pytest

from stage_gate_tuning_metric import BUDGET, CHECKPOINTS, score_curve, select_checkpoints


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


def test_nearest_uses_observed_values_and_earlier_tie():
    rows = [(x + 100, 7) for x in CHECKPOINTS]
    rows.extend([(9900, 2), (10100, 8)])
    selected = select_checkpoints(rows)
    assert selected[0] == {"checkpoint": 10000, "actual_step": 9900, "return": 2}
    assert score_curve(rows) == pytest.approx((2 + 7 * 148) / 149)


def test_same_evaluation_cannot_be_counted_twice():
    rows = [(15000, 10), *[(x, 10) for x in CHECKPOINTS[2:]]]
    with pytest.raises(ValueError, match='reused'):
        score_curve(rows)
