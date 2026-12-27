"""Recompute scores and select a winner from the study without contacting W&B."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shlex

from .best import save_best, select_winner
from .config import ROOT, RUNG_INDICES, check_sample, check_seeds, load, revision, train_settings, training_command
from .scoring import score_pair
from .storage import read_study
from .verify import verify
from .wrapper import study_options


def summarize(spec, trials):
    values, _ = verify(spec)
    counts = Counter(t["state"] for t in trials)
    report = dict(status="INCOMPLETE", expected=spec["run_cap"], states=dict(counts),
                  training_steps=None, trials=trials, winner=None)
    best = select_winner(spec, trials)
    if best is None:
        return report
    steps = 0
    for t in trials:
        meta = t["metadata"]
        if check_sample(meta["params"]) != spec:
            raise ValueError("Mismatched sweep")
        data = t["result_data"]
        complete = t["state"] == "COMPLETE"
        decisions = t["decisions"]
        if (len(decisions) not in (1, 2) or (complete and len(decisions) != 2)
                or [d["continue"] for d in decisions] != [True] * (len(decisions) - 1) + [complete]):
            raise ValueError("Inconsistent pruning decisions")
        last = 20 if complete else 5 * len(decisions)
        scores = []
        for index in RUNG_INDICES:
            if index > last:
                break
            curves = data["curves"]
            if index != last:
                curves = [c[:index + 1] for c in curves]
            score = score_pair(curves, values["t_max"], index)
            if index < 20:
                decision = decisions[index // 5 - 1]
                if decision["step"] != index // 5 or decision["mean_auc"] != score["mean_auc"]:
                    raise ValueError("Stored pruning score does not match raw curves")
            scores.append(score)
        if scores != data["scores"] or t["final_auc"] != (scores[-1]["mean_auc"] if complete else None):
            raise ValueError("Stored scores do not match raw curves")
        steps += sum(scores[-1]["actual_steps"])
    report["status"] = "COMPLETE"
    report["training_steps"] = steps
    report["winner"] = dict(parent_run_id=best["metadata"]["parent_run_id"],
                            trial_number=best["trial_number"], final_mean_auc=best["final_auc"],
                            mean_return=best["final_auc"] / (values["t_max"] // 2),
                            params=best["metadata"]["params"])
    return report


def final_commands(params, seeds):
    check_seeds([params["tune_seed_a"], params["tune_seed_b"]], seeds)
    # Leave checkpoint saving to the normal training config.
    values = dict(params)
    values.pop("save_model")
    if "test_seed" in values:
        values["test_seed"] = values["tune_final_test_seed"]
    return ["EPYMARL_EVAL_INTERVALS=40 " + shlex.join(training_command("python", values, s))
            for s in seeds]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("sweep_id")
    parser.add_argument("--final-seeds", nargs="+", type=int, default=[])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-complete", action="store_true",
                      help="Verify completion and Git revision without writing a report")
    mode.add_argument("--replace-best", action="store_true",
                      help="Explicitly select this completed sweep in best_params.json after audit")
    args = parser.parse_args()
    spec = load(args.sweep)
    values, _ = verify(spec, args.final_seeds)
    options = study_options(args.sweep_id, values)
    try:
        trials = read_study(**options)
    except KeyError:
        if args.check_complete:
            raise SystemExit(1)
        raise
    report = summarize(spec, trials)
    if args.check_complete:
        rev = revision()
        if not report["winner"] or any(t["metadata"].get("revision") != rev for t in trials):
            raise SystemExit(1)
        return
    out = ROOT / "results/tuning" / (options["study_name"] + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{report['states']} | {out}")
    if report["winner"] is None:
        raise SystemExit("INCOMPLETE: review missing, failed or interrupted trials before selection.")
    winner = report["winner"]
    save_best(ROOT, spec, args.sweep_id, winner, replace=args.replace_best)
    print(f"Actual training steps: {report['training_steps']}")
    print(f"Winner {winner['parent_run_id']} | AUC {winner['final_mean_auc']} | "
          f"average return {winner['mean_return']}")
    if "tune_final_test_seed" in values:
        print(f"These tuning settings use test_seed={values['test_seed']}. "
              f"Final commands use test_seed={values['tune_final_test_seed']}.")
    print(json.dumps(train_settings(winner["params"]), indent=2))
    for command in final_commands(winner["params"], args.final_seeds):
        print(command)


if __name__ == "__main__":
    main()
