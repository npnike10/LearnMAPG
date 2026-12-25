# Paired-seed tuning for cooperative MARL

Run commands from the repository root on Linux. **You create every sweep and start every agent manually.** Preparing, verifying and reporting never start training or submit sweeps.

## 1. Set up each machine

Use the same Git revision and working EPyMARL environment on each host. Install the additional packages once. A virtual environment can inherit the current simulator and PyTorch installation.

```bash
python -m venv --system-site-packages results/tuning/venv
source results/tuning/venv/bin/activate
python -m pip install -r tuning/requirements.txt
```

In each new terminal, activate that environment and source your private `local.env`. Set `WANDB_ENTITY`, use `WANDB_PROJECT=Marginal-Rewards`, and authenticate W&B on each host. Keep secrets out of YAML and Git. W&B agents use the `python` on your PATH. The wrapper enables online logging for both children.

## 2. Prepare and inspect

Choose the representative task, reference horizon T, tuning seed pair and configuration count before tuning any method in a family. Use the same inputs across comparable methods. The [LBF sweep](sweeps/mappo_lbf.yaml) uses TITAN with T = 10M, tuning seeds 1000 and 2000, and ten configurations. The [VMAS Dropout sweep](sweeps/mappo_vmas.example.yaml) and the final seeds below are examples.

```bash
python -m tuning.prepare mappo lbf --machine titan --horizon 10000000 --seeds 1000 2000
python -m tuning.verify tuning/sweeps/mappo_lbf.yaml --final-seeds 3000 4000 5000

python -m tuning.prepare mappo vmas --distributed --horizon 10000000 --seeds 1000 2000
python -m tuning.verify tuning/sweeps/mappo_vmas.yaml
```

- Inspect the generated YAML **and** the resolved settings printed by the verifier. Use `--count 15` to choose 15 configurations instead of the default 10. Use `--output` for another filename. Preparation refuses to replace different settings.
- Supply all proposed final seeds to `--final-seeds`. Reserve disjoint ten-seed blocks across independent runs because subprocess worker i uses seed + i. Reuse the same tuning pair for every configuration.
- Pass `--compare other.yaml` to verification to compare family settings, budgets and seeds. The verifier checks the entire generated YAML against the presets. Edit the source presets and regenerate when a change is intentional.
- The reference horizon must be a multiple of 40, with at least one full rollout per evaluation interval. Review any schedule tied to T or to a fixed step count. Keep the horizon used by the learner at T even when collection stops early.

### VMAS Dropout and Dispersion on A4000

Use separate sweep IDs for [Dropout](sweeps/mappo_vmas_dropout.yaml) and [Dispersion](sweeps/mappo_vmas_dispersion.yaml). Both use four agents, 100-step episodes, T = 5M, 15 configurations and seeds 1000 and 2000. Dropout uses energy coefficient 0.001. Dispersion uses four foods and sums the individual payouts without a time penalty. The generic `vmas` example uses a different Dropout setup.

With the environment from step 1 active, review the two files and their resolved settings.

```bash
python -m tuning.verify tuning/sweeps/mappo_vmas_dropout.yaml
python -m tuning.verify tuning/sweeps/mappo_vmas_dispersion.yaml
```

After review, execute each printed `wandb sweep` command once. With the two new short IDs, print the four agent commands.

```bash
python -m tuning.verify tuning/sweeps/mappo_vmas_dropout.yaml --sweep-id "${DROPOUT_ID:?}"
python -m tuning.verify tuning/sweeps/mappo_vmas_dispersion.yaml --sweep-id "${DISPERSION_ID:?}"
```

Run each printed agent command in its own prepared terminal. The A4000 profile uses GPUs 0 and 1 for Dropout and 2 and 3 for Dispersion. Each GPU runs one seed pair. The native simulator runs on CPU. Keep the checkout and local journals in place through reporting.

```bash
python -m tuning.report tuning/sweeps/mappo_vmas_dropout.yaml "${DROPOUT_ID:?}"
python -m tuning.report tuning/sweeps/mappo_vmas_dispersion.yaml "${DISPERSION_ID:?}"
```

### Presets for a new comparison

Review [protocol.yaml](protocol.yaml), the [algorithm preset](algorithms/mappo.yaml) and the [family preset](environments/lbf.yaml). Add a family by supplying its environment config, task key or map name, episode limit and backend. Add its training config under the algorithm's `families` entry. Family-specific `fixed` and `search` entries override the algorithm settings. Use the standard training entry point and document the algorithm's schedules. Keep fixed and tuned fields disjoint.

The initial MAPPO search independently draws learning rate in [0.0001, 0.001] and entropy coefficient in [0.001, 0.01] on log scales, q_nstep in {5, 10} and eps_clip in {0.05, 0.2}. The fixed backbone uses 128 hidden units, four epochs and soft targets with tau 0.01. LBF uses a feedforward policy with reward standardization off. VMAS uses a recurrent policy with reward standardization on. MAPPO samples actions during evaluation through its soft policy selector.

## 3. Allocate agents and launch manually

| Mode | When to use | Setup |
| --- | --- | --- |
| `--machine omen`, `titan`, `a4000` or `europa` | One independent sweep per machine | Keep all agents on that host. Use the same local journal directory, default `results/tuning`. Set `TUNING_JOURNAL_DIR` on every agent and for reporting if the checkout uses network storage. |
| `--distributed` | Pool hosts for a bottleneck sweep | Point every agent and the reporter at the same private PostgreSQL database with `TUNING_STORAGE_URL`. Use a PostgreSQL connection URI with a database owned by the tuning user. |

Each device entry in [machines.yaml](machines.yaml) represents one agent running two concurrent training processes on the same host. Each process uses 10 environment slots. A null device inherits the shell's GPU visibility. Use integer GPU indices or `cpu` to choose explicitly. Start with one pair per host and one CPU thread per seed. These are conservative starting values. Qualify capacity manually on representative tasks before adding device entries. Compare aggregate training steps per second, evaluation time, GPU memory, host memory and the delay between seeds at pruning points. Keep rollout and update sizes fixed.

1. Run the printed `wandb sweep` command once after review.
2. Run verification again with `--sweep-id` followed by the returned ID. Use the same YAML on each worker.
3. Run the printed `wandb agent` commands for the selected hosts, one per terminal. Each agent pulls new configurations as it finishes. Keep both seed processes together. No custom W&B scheduler is needed.

The W&B cap counts parent configurations. Only parents belong to the sweep. Children log original team returns under their own IDs. The parent links both IDs, the revision, the study and the decisions. Use the same code and installed Optuna version throughout a study. A new sweep ID creates a separate study.

## 4. Scoring and selection

At step zero and every T/40, evaluate 100 episodes in batches of 10. Collect through the first rollout reaching each absolute target. Both seeds pause at T/8 and T/4 for one paired decision per milestone. Optuna Hyperband (resources 1, 2, 4 and reduction factor 2) determines which trials are eligible for pruning. The workers continue in memory. The two seeds exit at T/2 if promoted. Asynchronous decisions depend on arrival order.

Each score is the mean of the two trapezoidal areas under unsmoothed original team return against actual environment steps. When a rollout crosses a cutoff, hold the last eligible return to the cutoff. Use the later observation only at subsequent cutoffs. Recompute each prefix from the raw observations. Dividing the area by the cutoff gives the time-average return. Only successful pairs reaching T/2 publish `final_mean_auc`.

```bash
python -m tuning.report tuning/sweeps/mappo_lbf.yaml "$SWEEP_ID" --final-seeds 3000 4000 5000
```

Use the original presets and journal or database. The report recomputes scores from stored seed histories without contacting W&B. It writes `results/tuning/epymarl-<id>.json` and prints the winner, training steps and optional final-run commands. Highest final mean AUC wins. An exact tie goes to the lower Optuna trial number. Transfer the selected settings across the family, changing task-specific inputs. Review the final commands before launching. They restore the usual model-saving default and use the same 41-point schedule through T with pruning disabled. Ordinary EPyMARL runs without `EPYMARL_EVAL_INTERVALS` keep their existing behaviour.

**Failure handling.** Preserve the journal or database and W&B logs. A seed failure ends the pair. The idle timeout defaults to 14,400 seconds between evaluations per active seed, adjustable with `TUNING_IDLE_SECONDS`. A killed parent can leave a RUNNING trial. An interrupted decision may already have influenced other trials. Review errors before retrying. Failed or stranded attempts consume a slot. Selection stays INCOMPLETE until the expected number of valid completed or pruned trials exists and at least one finishes. Use a fresh sweep after an unrecoverable failure. Never delete or silently replace attempts. If a W&B upload fails after Optuna finalization, reconcile the two records before using the data.

## Validation before production

```bash
python -m pytest -q tests/test_run_control.py tests/test_tuning_*.py tests/test_wandb_grouping.py
```

The tests use stubs and synthetic data. To exercise PostgreSQL, set `TUNING_TEST_POSTGRES_URL` to a disposable test database. Use separate credentials from production. Before paper use, manually qualify each backend with a small end-to-end check of actual W&B parent/child grouping, matching scores, exit behaviour, hardware capacity and, for distributed runs, shared connectivity. Preserve observed resource use and the number reaching T/2 when reporting experiments.

### Quick local LBF check on TITAN

Use a separate sweep ID and disposable seeds. The smallest valid T is 20,000 because each evaluation interval must accommodate a full rollout of 10 × 50 steps. Each seed reaches at most the 10,000-step target, with up to 21 evaluations of 100 episodes. The training loop finishes the crossing rollout.

```bash
python -m tuning.prepare mappo lbf --machine titan --horizon 20000 --seeds 91000 92000 --output results/tuning/lbf-smoke.yaml
python -m tuning.verify results/tuning/lbf-smoke.yaml
```

After inspecting the YAML, create the test sweep once.

```bash
python -m wandb sweep --entity "${WANDB_ENTITY:?}" --project Marginal-Rewards --name smoke-mappo-lbf results/tuning/lbf-smoke.yaml
```

In each of two prepared terminals on TITAN, use the same short test ID and run this command once.

```bash
SMOKE_ID=replace_with_test_id
TUNING_MACHINE=titan OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m wandb agent --count 1 "${WANDB_ENTITY:?}/Marginal-Rewards/${SMOKE_ID:?}"
```

Check for two parent runs, each linked to two seed runs. Look for decisions at 2,500 and 5,000 steps on surviving pairs and `final_mean_auc` only on completed pairs. Both pairs may finish without pruning. Stop the disposable sweep in W&B once the agents exit. The two agents exercise two of ten slots, so the study remains `INCOMPLETE` and cannot select a winner. Use a fresh sweep ID for the paper.
