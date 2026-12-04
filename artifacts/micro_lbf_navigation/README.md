# Paired navigation comparison on two-agent Micro-LBF

The earlier constrained pilot used seed 1, the fixed 4×4 two-agent cooperative task, one level-two food, sum scalarisation and a 50-step limit. Its resolved environment options had no start override. Reset always seeds native placement with zero. Food spawned at (2,1), agent 0 at (2,2) and agent 1 at (1,1), in zero-based (row,column) coordinates. Joint LOAD immediately produced individual rewards (0.5,0.5) and terminated successfully.

Before training, we fixed the new player positions at (0,0) and (0,3) with food still at (2,1). Both players have to move. Immediate LOAD fails. The joint sequence (SOUTH,SOUTH), (SOUTH,SOUTH), (NONE,WEST), (LOAD,LOAD) reaches readiness after three transitions and collects on step four. The wrapper passes the start option to both training and evaluation workers. The dynamics adapter enumerates from that reset observation and places its entire initial mass on it. Existing pilot runs used a different initial distribution.

## Protocol

The CPU arms use training seeds 1, 2 and 3, the original feedforward actor, shared critic, sum team reward, discount 0.99, five-step critic targets, learning rate 0.0007, and batches of ten complete episodes. Both shaping arms refit before every learner update. The constrained arm uses the recovered solver with a 0.0001 alignment margin and 0.0000001 feasibility tolerance. The unconstrained arm uses the original regularized tabular GEP. Every resolved config is included here. The named environment presets below only change starting positions, and enable measurement and paired evaluation.

For each checkpoint, all arms sample from their current categorical policies with identical uniform variates indexed by training seed, evaluation episode, agent and transition time. A change in episode length in another arm cannot shift those variates. Each checkpoint logs the actual evaluation episode count. A premature ten-episode flush discovered in the initial launch was corrected before the reported runs. Only runs with complete 100-episode checkpoints enter these results.

The primary metric is the arithmetic mean of six unshaped evaluation returns (initial, approximately 50k, 100k, 150k, 200k, final). Training stops between whole batches. CSVs include exact environment steps. A ready state has both players adjacent to the food. First arrival counts elapsed transitions, including a ready state first observed at timeout. Misses contribute 50. A successful collection requires passing through readiness. Conditional collection divides successful episodes by episodes ever ready, with an empty cell for a zero denominator. In the curves, conditional collection pools those denominators across seeds; the other panels average the three seed means.

## Reproduce from the branch root

```bash
for seed in 1 2 3; do
  for arm in vanilla unconstrained constrained; do
    bash scripts/analysis/run_micro_lbf_navigation.sh "$arm" "$seed"
  done
done
python scripts/analysis/report_micro_lbf_navigation.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q tests
```

`checkpoints.csv` contains all four outcomes, conditional denominators and episode counts. `paired_returns.csv` contains the three per-seed contrasts and their means. `solver.csv` covers every constrained agent fit, including direct acceptance, fallback to constrained optimization, feasibility and numerical certification through the regularized objective bound. The `constrained` column counts fits that needed constrained optimization.

## Outcome

Over the six evaluations, vanilla MAA2C averaged 0.6672, unconstrained LearnMAA2C averaged 0.0294 and constrained LearnMAA2C averaged 0.0150. Vanilla won on all three seeds. At the final checkpoint it reached readiness and collected in 300/300 episodes, taking 5.22 steps to first readiness on average. The constrained arm reached readiness in 0/300, making conditional collection undefined. The unconstrained arm reached readiness in 9/300 and collected in 1/9 of those episodes (49.43 capped steps). Earlier failures included coordination after arrival: at 200k on seed 3 the unconstrained arm reached readiness in 89/100 episodes but collected in 17/89.

All 3,020 constrained-arm agent fits required constrained optimization and passed feasibility. Of these, 2,748 met the global numerical certificate threshold, including the bound roundoff allowance. The other 272 fits used verified feasible candidates with unresolved objective gaps. The largest reported upper-bound gap was 54.79.
