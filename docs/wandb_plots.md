# Publication plots from local W&B runs

`scripts/analysis/plot_wandb.py` discovers local `.wandb` files recursively under this repository's `wandb/` and `results/` directories, deduplicating copies by W&B run ID. The root `plot_wandb.py` command remains a compatibility entry point. It reads local runs, including offline runs; no W&B login or network connection is needed. Install the repository requirements first. The reader uses W&B's internal record format, so a future W&B upgrade may require a reader update.

```bash
python scripts/analysis/plot_wandb.py --list
python scripts/analysis/plot_wandb.py --list --filter env_args.n_agents=12
python scripts/analysis/plot_wandb.py --task gymma_StageGateMMDP-v0 \
  --alg learnmaa2c_gt --alg maa2c_stage_gate_mmdp \
  --filter env_args.n_agents=12 --format svg pdf png \
  --max-step 1000000 --smooth 5
```


## Select by W&B display name

```bash
python scripts/analysis/plot_wandb.py --list-names
python scripts/analysis/plot_wandb.py \
  --run-name YOUR_EXACT_DISPLAY_NAME \
  --format svg pdf png --max-step 1000000
```

An exact display-name match selects all local training runs with that name and infers their task and method. Repeat `--run-name` to compare methods; the existing config checks still reject incompatible experiments. Display names and W&B's actual `group` field are different: `--group EXACT_GROUP` selects that field instead. `--list-names` shows both. It does not interpret W&B workspace section headings or expand a sweep summary into its child runs.

To select runs directly from W&B, including runs absent locally or renamed online:

```bash
python scripts/analysis/plot_wandb.py --source wandb \
  --project "$WANDB_ENTITY/$WANDB_PROJECT" \
  --run-name YOUR_EXACT_DISPLAY_NAME --format pdf png
```

Online mode requires W&B credentials and network access and reads full histories using `scan_history`. Local mode uses the saved display name, which may predate an online rename. No runs are uploaded or modified by plotting. Both modes print the matched run IDs. Review these and the contributing replicate counts before using a figure in the paper.

Repeat `--task` for separate figures and `--alg` for methods on each figure. Names must match `--list` exactly. If matching runs contain different configurations, the script lists each configuration with its run IDs and copyable `--alg-filter` options, then stops. Choose one option for each method and append its filters to the command. The special value `<missing>` selects an absent field (quote it as shown in the output). Filters apply to all methods; use `--alg-filter maa2c:lr=0.0005` for a method-specific filter (repeat as needed). JSON values such as `true`, `12`, and `null` are supported; strings can be supplied directly. Seed fields and W&B bookkeeping are excluded from configuration comparison. Check that selected runs are independent replicates; the script does not infer this from seeds or eliminate duplicate runs.

The default metric is `test_return_mean`, and the x-axis uses W&B's `_step`, which the repository logger records as environment steps. Override with `--metric` or `--x-key`. The script reads the full history, without random sampling. `--smooth N` applies a trailing moving average over N logged points to each replicate before aggregation (default 1: no smoothing). `--max-step` crops recorded points before smoothing. Replicates are linearly interpolated onto the union of their observed timesteps, only within each replicate's recorded range. The solid line is the mean and shading is ±1 population standard deviation of the contributing replicates at each step. Replicate counts can therefore decrease near the edges; counts are printed, and one replicate has zero standard deviation.

The default 'ours' is logged as `learnmaa2c_gt` and displayed first as `LearnMAA2C (ours)`; use `--ours` to change its logged name. Rename methods with `--label alg=DisplayName` and specify colors with `--color alg='#hexcode'`. Default colors are deterministic from the logged method name and independent of the methods included in a figure; override colors if two happen to look too similar. Use the same overrides for every figure. `--xlabel`, `--ylabel`, `--title`, `--output`, and `--wandb-dir` customize output. PNG export defaults to 320 dpi and rejects values below 320. PDF and SVG retain vector lines and editable text. Existing files with the same task and metric name are overwritten.

## Shared presentation gallery

Open [the experiment plot index](../results/plots/index.md) to pick a current figure by environment and task. Each comparison uses a stable filename across seed and checkpoint updates. Named pilot and earlier seed subsets are available in [the archive](../results/plots/archive/index.md).

Use the following publisher with figures rendered from W&B, Sacred, or an archived checkpoint table. Give the figure the full task title, use evaluation team return against environment steps, and label each method with its actual seed count. For paired checkpoints, shade one sample SD across training seeds when multiple seeds contribute. Keep vanilla, marginal-GT and DR-GT together for oracle comparisons. Give learned-reward comparisons a separate comparison name.

```bash
python scripts/analysis/publish_plot.py figure.png --svg figure.svg \
  --environment Micro-LBF --task Foraging-micro-4x4-2p-1f-coop-v3 \
  --comparison random-start-mappo-dae-nstep-gt \
  --label "Foraging-micro-4x4-2p-1f-coop-v3 · randomized starts · four-arm MAPPO and DAE-inspired n-step comparison" \
  --snapshot paired-pilot-3-seeds-150k
```

Use the same environment, task, and comparison for a refresh. Include a distinct `--snapshot` when preserving a pilot or earlier seed subset. PNG is ready to insert in a slide, and optional SVG retains the source figure's vector detail. The shared gallery lives in the Git-ignored `results/` directory on this machine. Keep the source data and figure recipe with the experiment so the gallery can be rebuilt on another checkout.
