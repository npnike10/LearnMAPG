"""Score paired, unsmoothed team evaluations using actual environment steps."""

import math


def _area(curve, interval, index):
    if not isinstance(curve, (list, tuple)) or len(curve) != index + 1:
        raise ValueError(f"Expected a complete evaluation history through index {index}")
    cutoff = index * interval
    segments = []
    for i, point in enumerate(curve):
        if (not isinstance(point, dict) or type(point.get("index")) is not int
                or point["index"] != i):
            raise ValueError(f"Missing or out-of-order evaluation at index {i}")
        step, value = point.get("step"), point.get("value")
        if (type(step) is not int or not i * interval <= step < (i + 1) * interval
                or (i == 0 and step != 0)):
            raise ValueError(f"Evaluation step outside the scheduled window at index {i}")
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"Expected a finite team return at index {i}")
        if i:
            if step > cutoff:
                # The crossing rollout's updated policy is only eligible at later cuts.
                segments.append((cutoff - previous_step) * previous_value)
            else:
                segments.append((step - previous_step) * (previous_value / 2 + value / 2))
        previous_step, previous_value = step, value
    area = math.fsum(segments)
    if not math.isfinite(area):
        raise ValueError("Nonfinite evaluation AUC")
    return area


def score_pair(curves, horizon, index):
    """Score exactly two raw prefixes. Never insert synthetic points into either history."""
    if type(horizon) is not int or horizon <= 0 or horizon % 40:
        raise ValueError("Expected a positive integer reference horizon divisible by 40")
    if type(index) is not int or index not in (5, 10, 20):
        raise ValueError("Expected a decision index of 5, 10 or 20")
    if not isinstance(curves, (list, tuple)) or len(curves) != 2:
        raise ValueError("Expected two seed histories")

    interval = horizon // 40
    cutoff = index * interval
    areas = [_area(curve, interval, index) for curve in curves]
    mean_auc = areas[0] / 2 + areas[1] / 2
    return {
        "cutoff": cutoff,
        "seed_aucs": areas,
        "mean_auc": mean_auc,
        "mean_return": mean_auc / cutoff,
        "actual_steps": [curve[-1]["step"] for curve in curves],
    }
