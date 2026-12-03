# Fixed-policy feature GEP on 13-agent StageGate

From the feature checkout, reproduce the CPU report with:

```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/analysis/feature_gep.py --output results/feature_gep/report.json
```

The default run uses seed 1515895235, horizon 50, 10,000 observed training transitions per data regime, and 500 Adam updates. Each held-out dataset contains complete episodes totaling at least 500 transitions. The sampled solve uses up to 128 contexts and two action pairs. All fitted solutions are scored against A's exact regularized objective. The JSON contains per-agent signal, noise, ratio, retention, and solver status for every comparison.

Median percentage of A's ratio across agents, using exact expectations under a uniform evaluation policy:

| Width | Random features | Learned on uniform data | Learned on progress data |
|---|---:|---:|---:|
| 13 | 100% | 100% | 100% |
| 12 | 1.93% | 1.22% | 5.94% |
| 8 | 0.092% | 0.166% | 0.070% |

The uniform training set never visited the final gate. The progress policy visited it 753 times. Better coverage helped the 12-feature representation, but prediction training gave little consistent advantage at width 8.

With 13 learned features trained on progress data, the uniform evaluation batch produced fallback potentials for every agent even with true successors. On the progress evaluation batch, median retention was 99.99% with sampled true successors and 1.75% with the learned delta model on identical queries. Thus both coverage and successor error can matter even when the representation spans A's solution.

These results use one seed, one sampled query set per evaluation policy, and controlled fixed policies. They measure the learnability objective, not task return or the cause of a historical training run's failure.
