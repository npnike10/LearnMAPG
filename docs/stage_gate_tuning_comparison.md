# Comparing the two random-search cohorts

The planned search comprises six sweeps: for each of MAA2C, DrMAA2C-GT, and LearnMAA2C-GT, 30 mixed hard/soft trials followed by 30 trials with soft updates fixed to tau=0.01. A trial is one sampled configuration evaluated on three training seeds, not one seed run. Thus the intended total is 60 trials / 180 seed runs per algorithm, or 180 trials / 540 seed runs overall.

The second cohort concentrates additional search effort on soft updates. Describe this as two random-search cohorts with different search spaces; it is not 60 uniformly sampled trials from one unchanged space. The old cohort's steps_to_target and the new cohort's logged mean return are not compared directly.

## Register the sweeps

Copy `configs/analysis/stage_gate_tuning_comparison.example.json` to `configs/analysis/stage_gate_tuning_comparison.json` and fill in your W&B entity, project and six sweep IDs.

## Collect and score

From an authenticated terminal, after all six IDs are filled:

```bash
python scripts/analysis/compare_stage_gate_sweeps.py --refresh
```

This is read-only with respect to W&B. It downloads full, unsampled original `test_return_mean` histories for each trial's recorded seed-run IDs, and recomputes every trial's score with `src/stage_gate_tuning_metric.py`, including trials that already log the new metric. It neither launches training nor uploads metrics.

The score uses 149 fixed checkpoints from 10,000 to 1,490,000 environment steps within the 1.5M-step budget. Each checkpoint selects the nearest actual evaluation within 5,000 steps, choosing earlier evaluations on ties and rejecting reused evaluations. Checkpoint returns are averaged within each seed; the three seed scores are averaged equally per trial. No smoothing, interpolation, early-maximum score, or best-seed selection enters the ranking.

The plan requires StageGateMMDP-v0 with 10 agents, a 50-step horizon, summed original task rewards, greedy evaluation over 50 episodes, and the same training budget. Child configs validate the effective target update, including soft-only trials whose summary configs inherit tau from the algorithm YAML. Replicates that differ beyond seeds are excluded. Missing histories, mappings, failed/running seeds, missing checkpoints, incompatible tasks, or reused seed runs are reported and excluded. Other configurations are ranked; incomplete sets are never silently averaged.

An existing archived MAA2C trial is excluded by this stricter check: its seeds differ in use_rnn and standardise_rewards, among other settings. The older retrospective report did not check those fields. The new workflow does not treat it as one replicated configuration. This does not change the previously reported MAA2C winner.

## Read the results

Default output is the ignored `results/tuning_comparison/`:

- `ranking.md`: pooled rankings per algorithm, display names/IDs, cohort, score, seed scores, target-update type, best soft candidate, and exclusions.
- `scores.json`: full effective winning/candidate configs and every selected evaluation for audit; compatible with the summary uploader's `--input` option.
- `curves.json.gz`: portable original evaluation histories, full seed configs, identities, source commits when available, original sweep objectives, and the frozen comparison plan.
- `manifest.json`: snapshot checksum and plan.

Only exactly 30 eligible trials in each cohort produces COMPLETE status. Until then, leaders are provisional and the command exits with code 1 after saving the report. It also reports excess trials rather than silently truncating a sweep. A snapshot/collection failure does not imply any trial should be replaced; inspect exclusions before allocating more runs.

Reproduce an existing snapshot offline with:

```bash
python scripts/analysis/compare_stage_gate_sweeps.py
```

Offline reproduction uses the snapshot's frozen plan and verifies its checksum. To incorporate later completions or plan changes, rerun with `--refresh`. It replaces the working snapshot, so preserve a final snapshot before refreshing again.

The main ranking pools both cohorts and permits hard updates to win. The best soft candidate is additionally shown; restricting final selection to soft updates would be a different selection rule and must be stated explicitly. Exact score ties share a rank. Duplicate configurations sampled independently remain separate trials, with their own three-seed scores. The primary metric measures performance throughout training, not a guarantee of stability on fresh seeds or other agent counts.

## Preserve the final comparison

After verifying the cohort counts and exclusions, preserve the final result using the repository artifact layout:

```bash
mkdir -p artifacts/data/stage_gate_60_trials artifacts/manifests/stage_gate_60_trials
cp results/tuning_comparison/curves.json.gz artifacts/data/stage_gate_60_trials/
cp results/tuning_comparison/manifest.json results/tuning_comparison/scores.json artifacts/manifests/stage_gate_60_trials/
cp results/tuning_comparison/ranking.md docs/stage_gate_60_trial_results.md
```

Commit those curated files after reviewing the results. To reproduce the archived result, copy its curves and manifest into an empty output directory, then invoke the comparator with `--output THAT_DIRECTORY`. Keep the existing earlier tuning archive intact. Final evaluation should use fresh seeds after selecting configurations.

If desired, preview the existing W&B summary updates with:

```bash
python scripts/analysis/upload_stage_gate_scores.py --input results/tuning_comparison/scores.json
```

Add `--apply` only when intentionally uploading scores. Uploading summary values does not change the old sweeps' objectives.

## Use local W&B logs instead of downloading

```bash
python scripts/analysis/compare_stage_gate_sweeps.py --local
```

This mode makes no W&B API calls and needs no login. It searches this repository's `wandb/` and `results/` (including sweep archives). Pass repeated `--log-root PATH` options to select other archive directories. It matches sweep IDs from local run headers, reads the final saved seed mappings/config updates, and checks recorded exit status. Repeated copies of a run are deduplicated; a complete copy is preferred. Missing logs and incomplete trials are explicitly reported rather than retrieved from the network. Local copies do not necessarily include runs executed on another machine, deleted logs, or online-only renames/status changes.

Local results go to `results/tuning_comparison_local/`, separate from an ongoing online collection. Reproduce that snapshot without re-reading logs with `python scripts/analysis/compare_stage_gate_sweeps.py --output results/tuning_comparison_local`. Use repeatable `--log-root PATH` options to replace default search roots. `--refresh` remains the explicit online mode; do not combine it with `--local`. Both collectors use the same scorer and validation logic.
