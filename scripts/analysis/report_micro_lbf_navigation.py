"""Summarize completed paired navigation runs from Sacred, keeping exact evaluation steps."""
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def write_csv(path, rows):
    with path.open("w") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    out = Path("artifacts/micro_lbf_navigation")
    out.mkdir(parents=True, exist_ok=True)
    rows, solver_stats, configs, summaries = [], [], {}, {}
    arms = ["vanilla", "unconstrained", "constrained"]
    for path in sorted(Path("results/sacred").glob("*/*/*/config.json"), key=lambda p: int(p.parent.name)):
        config = json.loads(path.read_text())
        if not config["env_args"].get("navigation_start") or config["t_max"] != 250000:
            continue
        run = path.parent
        if json.loads((run/"run.json").read_text())["status"] != "COMPLETED":
            continue
        arm = config["name"].removeprefix("navigation_")
        configs[arm, config["seed"]] = (run, config)
    for arm in arms:
        for seed in (1, 2, 3):
            run, config = configs[arm, seed]
            (out/f"{arm}_seed{seed}_config.json").write_text(json.dumps(config, indent=2)+"\n")
            d = json.loads((run/"metrics.json").read_text())
            def values(name):
                return d[name]["values"]
            assert set(values("test_episode_count")) == {100}
            scores = values("test_return_mean")
            steps = d["test_return_mean"]["steps"]
            assert len(steps) == 6 and steps[0] == 0 and steps[-1] >= 250000
            for k, (step, score, reached, arrival) in enumerate(zip(
                steps, scores, values("test_reached_ready_mean"), values("test_first_ready_steps_mean"), strict=True
            )):
                n = config["test_nepisode"]
                ready, collected = round(n*reached), round(n*score)
                assert 0 <= collected <= ready <= n and 0 <= arrival <= 50
                rows.append(dict(arm=arm, seed=seed, checkpoint=k, step=step, episodes=n,
                                 team_return=score, reached_fraction=reached, capped_arrival=arrival,
                                 collected=collected, reached=ready,
                                 collect_given_ready=collected/ready if ready else None))
            summaries[arm, seed] = (mean(scores), scores[-1])
            if arm == "constrained":
                for i in range(2):
                    prefix = f"gep_agent_{i}_"
                    gaps = values(prefix+"min_shaped_gap")
                    solver_stats.append(dict(seed=seed, agent=i, fits=len(gaps),
                        constrained=sum(values(prefix+"constrained")), certified=sum(values(prefix+"certified")),
                        feasible=sum(g >= 1e-4-1e-7 for g in gaps), min_gap=min(gaps),
                        max_optimality_gap=max(values(prefix+"optimality_gap"))))
    pairs = []
    for seed in (1,2,3):
        row = dict(seed=seed)
        for idx, metric in enumerate(("average", "final")):
            for arm in arms:
                row[f"{metric}_{arm}"] = summaries[arm,seed][idx]
            for a,b in (("constrained","vanilla"),("constrained","unconstrained"),("unconstrained","vanilla")):
                row[f"{metric}_{a}_minus_{b}"] = summaries[a,seed][idx]-summaries[b,seed][idx]
        pairs.append(row)
    pairs.append({k: "mean" if k=="seed" else mean(r[k] for r in pairs) for k in pairs[0]})
    write_csv(out/"paired_returns.csv", pairs)
    write_csv(out/"checkpoints.csv", rows)
    write_csv(out/"solver.csv", solver_stats)
    fig, axes = plt.subplots(2,2,figsize=(10,7), constrained_layout=True)
    for ax, key, title in zip(axes.flat, ("team_return","reached_fraction","capped_arrival","collect_given_ready"),
                              ("Unshaped team return","Reached collection-ready","Steps to first ready (cap 50)","Collected given ready")):
        for arm in arms:
            groups = [[r for r in rows if r["arm"]==arm and r["checkpoint"]==k] for k in range(6)]
            y = [sum(r["collected"] for r in g)/(sum(r["reached"] for r in g) or float("nan")) if key=="collect_given_ready"
                 else mean(r[key] for r in g) for g in groups]
            ax.plot([mean(r["step"] for r in g)/1000 for g in groups], y, marker=".",label=arm)
        ax.set(title=title,xlabel="Environment steps (thousands)",ylim=(0,50 if key=="capped_arrival" else 1))
    axes[0,0].legend()
    fig.savefig(out/"learning_curves.png",dpi=160)


if __name__ == "__main__":
    main()
