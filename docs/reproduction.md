# Reproducing analyses and figures

Analysis entry points live in `scripts/analysis/`. Run these commands from the repository root with the repository requirements installed.

## Historical Stage-Gate hyperparameter selection

The historical curves and reports are local-only. Use the [cohort comparison guide](stage_gate_tuning_comparison.md) to compare existing mixed and soft-only sweeps across all three algorithms.

```bash
python scripts/analysis/rerank_stage_gate.py
pytest -q tests/test_stage_gate_tuning.py tests/test_stage_gate_comparison.py tests/test_wandb_plot_selection.py
```

The re-ranking reads the compressed evaluation curves in `artifacts/data/stage_gate_tuning_curves.json.gz` without W&B access or the original local log directories. The archive contains the original, unsmoothed evaluation curves and configurations for available tuning seeds, plus sweep-summary identities and seed mappings. Its checksum is in `artifacts/manifests/stage_gate_curve_archive.json`.

The command regenerates the local selection report and `artifacts/manifests/stage_gate_tuning_scores.json`, which records every selected timestep, return, score, and exclusion. See the report for the scoring definition and all rankings. The archive covers the original 10-agent Stage-Gate tuning experiment.

`--refresh-from-logs` intentionally rebuilds the curve archive from `wandb/` and `results/sweep_archives/`. Keep that option out of routine reproduction commands.

## Plotting and W&B

See [the plotting guide](wandb_plots.md) for display-name selection, task/method filters, exports, and an optional online source. Working plots go to the ignored `plots/` directory.

Existing W&B scores can be previewed with `python scripts/analysis/upload_stage_gate_scores.py`. Adding `--apply` writes the saved scores and scoring version to existing summary runs, using your W&B credentials. The offline archive remains the reproducibility record.

Raw `.wandb` files, model checkpoints, local batch logs, and temporary diagnostics remain ignored under `wandb/`, `results/`, and `plots/`. If a later paper result needs additional raw data, publish a versioned archive and add its persistent download link and checksum to `artifacts/manifests/` before release.
