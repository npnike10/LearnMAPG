# Reproducing analyses and figures

Analysis entry points live in `scripts/analysis/`; shared training/scoring code lives in `src/`. Commands below run from the repository root with the repository requirements installed.

## Hyperparameter selection

The historical curves and reports are local-only. For a new dataset, provide local sweep logs and use `--refresh-from-logs`.

```bash
python scripts/analysis/rerank_stage_gate.py
pytest -q tests/test_stage_gate_tuning.py tests/test_wandb_plot_selection.py
```

The re-ranking reads the local, compressed evaluation curves in `artifacts/data/stage_gate_tuning_curves.json.gz`; it needs neither W&B access nor the original local log directories. The archive contains the original, unsmoothed evaluation curves and configurations for available tuning seeds, plus sweep-summary identities and seed mappings. Its checksum is in `artifacts/manifests/stage_gate_curve_archive.json`.

The command regenerates the local selection report and `artifacts/manifests/stage_gate_tuning_scores.json`, which records every selected timestep, return, score, and exclusion. See the report for the scoring definition and all rankings. These archived curves are specific to the original 10-agent Stage-Gate tuning experiment; they are not a release of all training runs or checkpoints.

`--refresh-from-logs` intentionally rebuilds the curve archive from `wandb/` and `results/sweep_archives/`. Keep that option out of routine reproduction commands.

## Plotting and W&B

See [the plotting guide](wandb_plots.md) for display-name selection, task/method filters, exports, and an optional online source. Working plots go to the ignored `plots/` directory.

Existing W&B scores can be previewed with `python scripts/analysis/upload_stage_gate_scores.py`. Adding `--apply` writes the saved scores and scoring version to existing summary runs, using your W&B credentials. The offline archive remains the reproducibility record.

Raw `.wandb` files, model checkpoints, local batch logs, and temporary diagnostics remain ignored under `wandb/`, `results/`, and `plots/`. If a later paper result needs additional raw data, publish a versioned archive and add its persistent download link and checksum to `artifacts/manifests/` before release.

## New Stage-Gate tuning sweeps

MAA2C and DrMAA2C-GT Stage-Gate sweep YAMLs all maximize `stage_gate_mean_eval_return` using the shared `src/stage_gate_tuning_metric.py`. They set `t_max=1500000` and `test_interval=5000`. Existing sweep IDs retain their server-side metric configuration; resuming an older `steps_to_target` sweep does not adopt the edited YAML.

For DrMAA2C, from an authenticated terminal in this repository and the training environment:

```bash
wandb sweep --entity $WANDB_ENTITY --project $WANDB_PROJECT \
  src/search.config.wandb.drmaa2c_gt_stage_gate_mmdp.yaml
# Use the NEW sweep ID printed by that command:
wandb agent $WANDB_ENTITY/$WANDB_PROJECT/NEW_SWEEP_ID
```

Run the agent from this repository, which contains the updated scorer. Each sampled configuration trains three seeds by default (`SWEEP_NUM_SEEDS`). `wandb sweep --resume ...` only resumes a sweep's scheduling state; a running agent is still needed to execute training. Source-worktree cleanup holds should be removed only after the associated sweep has resumed or is permanently finished; they do not launch training.

MAA2C, DrMAA2C-GT, and LearnMAA2C Stage-Gate tuning fix soft target updates to `tau=0.01` in their respective `src/config/algs/*_stage_gate_mmdp.yaml` files. The retained MAA2C and DrMAA2C-GT sweep configs do not search target-update type or rate. Create a new sweep from the corresponding `src/search.config.wandb.*_stage_gate_mmdp.yaml` to use this search space; resuming an existing sweep retains its original parameters.

For the planned 30 mixed + 30 soft-only trials per algorithm, use [the combined comparison workflow](stage_gate_tuning_comparison.md). It supports all three algorithms and recomputes a common score from seed histories regardless of each sweep's original metric. The earlier `rerank_stage_gate.py` remains the reproducibility entry point for the original two-algorithm archive.

To create the DrMAA2C soft-only sweep, save its ID into the comparison plan, and start one agent for 30 trials in one command, run `python scripts/analysis/launch_drmaa2c_soft_sweep.py` from an authenticated training terminal. The launcher refuses to create a duplicate if the plan already contains its sweep ID.

## Tuning runtime

New Stage-Gate tuning wrapper processes disable optional exact policy-gradient diagnostics by default (`pg_diagnostics_enabled=False`). The resolved setting is recorded in W&B's parent and seed configs. An explicit sweep argument overrides this default. Regular training defaults, the evaluation interval/episode count, seed count, training budget, and learner math are unchanged. Both old- and new-metric Stage-Gate sweeps using this checkout benefit when they start a new trial. Other environment wrappers retain their diagnostic defaults.

An already-running wrapper keeps its original settings for all its seeds; there is no restart or mutation of an active trial. An agent launches a fresh wrapper process for its next trial and picks up this change from disk. An agent using another worktree needs the updated wrapper in that checkout before future trials benefit.

A tuning trial consists of three sequential training seeds. Stage-Gate tuning also evaluates every 5,000 steps, versus the regular Stage-Gate environment default of 38,000 steps. More frequent evaluation is part of the fixed scoring protocol and should not be reduced mid-search. Removing optional diagnostics saves their measured overhead, not the cost of the three seeds or required evaluations.

The 10,000-step scoring grid does not make evaluation schedules interchangeable. A larger evaluation interval changes which observed returns are closest to that grid and can change scores/rankings, especially for unstable policies. Even intervals that satisfy the 5,000-step nearest-evaluation tolerance are not guaranteed equivalent. Tuning therefore retains its 5,000-step evaluation interval throughout these cohorts.
