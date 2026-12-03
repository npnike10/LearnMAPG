"""Shared fixed-budget Stage-Gate sweep scoring for logged evaluation curves."""
from bisect import bisect_left
import math

BUDGET = 1_500_000
CHECKPOINT_SPACING = 10_000
CHECKPOINTS = tuple(range(CHECKPOINT_SPACING, BUDGET, CHECKPOINT_SPACING))
MAX_CHECKPOINT_DISTANCE = 5_000
METRIC = "stage_gate_mean_eval_return"
SCORING_VERSION = "nearest_eval_v1"


def select_checkpoints(rows):
    """Select actual in-budget evaluations; ties go to the earlier evaluation.

    Every checkpoint must have a distinct evaluation within 5,000 steps.
    Duplicate logged steps retain their last value. No smoothing is applied.
    """
    points = {}
    for step, value in rows:
        try:
            x, y = float(step), float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x) and math.isfinite(y) and 0 <= x <= BUDGET:
            points[x] = y
    steps = sorted(points)
    selected, used = [], set()
    for checkpoint in CHECKPOINTS:
        index = bisect_left(steps, checkpoint)
        candidates = steps[max(0, index - 1):index + 1]
        if not candidates:
            raise ValueError(f"no evaluation covering checkpoint {checkpoint}")
        step = min(candidates, key=lambda x: (abs(x - checkpoint), x))
        if abs(step - checkpoint) > MAX_CHECKPOINT_DISTANCE:
            raise ValueError(f"no evaluation within {MAX_CHECKPOINT_DISTANCE} steps of checkpoint {checkpoint}")
        if step in used:
            raise ValueError(f"evaluation at {step:g} would be reused for checkpoint {checkpoint}")
        used.add(step)
        selected.append({"checkpoint": checkpoint, "actual_step": step, "return": points[step]})
    return selected


def score_curve(rows):
    selected = select_checkpoints(rows)
    return sum(point['return'] for point in selected) / len(selected)
