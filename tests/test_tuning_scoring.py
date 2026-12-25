"""Analytic examples for clipping unsmoothed return curves to a common horizon."""

from copy import deepcopy

import pytest

from tuning.scoring import score_pair


def curve(steps, f):
    return [{"index": i, "step": step, "value": f(step)} for i, step in enumerate(steps)]


def test_cutoff_uses_actual_steps_and_holds_last_eligible_return_only():
    # For y=t up to t=42 the triangle contributes 882. The flat tail adds 336.
    rising = curve([0, 12, 27, 30, 42, 51], lambda t: t)
    negative = curve([0, 10, 21, 34, 41, 50], lambda t: -4)
    curves = [rising, negative]
    original = deepcopy(curves)
    scores = score_pair(curves, 400, 5)
    assert scores == {
        "cutoff": 50, "seed_aucs": [1218, -200], "mean_auc": 509,
        "mean_return": 509 / 50, "actual_steps": [51, 50],
    }
    assert curves == original
    rising[-1]["value"] = -1e6
    assert score_pair(curves, 400, 5) == scores
    # At the next decision t=51 counts, and no synthetic t=50 should remain.
    rising[-1]["value"] = 51
    rising.extend(curve(range(0, 101, 10), lambda t: t)[6:])
    negative.extend(curve(range(0, 101, 10), lambda t: -4)[6:])
    assert score_pair(curves, 400, 10)["seed_aucs"] == [5000, -400]


@pytest.mark.parametrize("index", [5, 10, 20])
def test_exact_endpoints_are_included_in_trapezoids(index):
    steps = range(0, index * 10 + 1, 10)
    first = curve(steps, lambda t: 4 if t == 0 else 0)
    last = curve(steps, lambda t: 8 if t == index * 10 else 0)
    assert score_pair([first, last], 400, index)["seed_aucs"] == [20, 40]


@pytest.mark.parametrize("position,field,value", [
    (0, "step", 1), (1, "step", 9), (1, "step", 20), (1, "step", 10.0),
    (1, "index", True), (1, "index", 2), (5, "step", 60), (5, "step", 49),
    (4, "value", True), (1, "value", None), (5, "value", float("inf")),
    (0, "value", float("nan")),
])
def test_bad_second_seed_is_never_silently_dropped(position, field, value):
    first = curve(range(0, 51, 10), lambda t: 1)
    second = deepcopy(first)
    second[position][field] = value
    with pytest.raises(ValueError):
        score_pair([first, second], 400, 5)


@pytest.mark.parametrize("horizon,index", [(401, 5), (0, 5), (400.0, 5), (400, 4), (400, 5.0)])
def test_bad_decision_request(horizon, index):
    first = curve(range(0, 51, 10), lambda t: 1)
    with pytest.raises(ValueError):
        score_pair([first, first], horizon, index)


def test_only_complete_requested_prefixes_of_two_seeds():
    first = curve(range(0, 51, 10), lambda t: 1)
    for curves in ([first], [first] * 3, [first, first[:-1]], [first + first[:1], first]):
        with pytest.raises(ValueError):
            score_pair(curves, 400, 5)
