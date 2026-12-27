# Tuning reference

[Launch checklist](README.md)

## One-time setup

Run from the repository root on Linux with the working EPyMARL environment active. Check that tmux is installed. Use the same Git revision and Optuna version across participating hosts.

```bash
bash tuning/setup.sh
```

Setup creates or reuses `results/tuning/venv` with the base environment's PyTorch. It installs the tuning tools, LBF, RWARE, VMAS, POGEMA with its pinned Toolbox generator, and Jumanji Cleaner with CPU JAX. Run it again after dependency changes, between sweeps.

Setup creates `local.env` only if missing. Set `WANDB_ENTITY` and `WANDB_PROJECT=Marginal-Rewards` there. Follow the [launch checklist](README.md) to activate the environment in each tmux window.

If `local.env` exports `WANDB_API_KEY` or you already have a saved W&B login on this host, skip login. Otherwise run `python -m wandb login` once under your account on this host. Keep credentials out of Git. Editing training defaults changes the protocol ID.

## What to check before launch

- Confirm the Git revision, W&B team, `Marginal-Rewards` project, machine, GPUs and storage.
- Review the task, horizon, evaluations, seeds, budget, search space and fixed settings. Resolve any mismatch before creating the sweep.
- Save the YAML path, Git revision and short sweep ID together. Keep the checkout, presets, environment and storage unchanged while the sweep runs.
- For production, omit `--count` on the agent. Agents keep requesting configurations until the sweep ends. With `run_cap: 15`, they share 15 configurations total. Each configuration trains two seeds together.

## Report the winner

The last agent updates `results/tuning/best_params.json` with the tuned values and W&B sweep and run IDs. It ranks the saved Optuna scores once all slots finish or prune. A new completed sweep replaces that algorithm and family's entry. Failed or incomplete sweeps leave the file unchanged.

The file is local to the finishing machine. To share one file, set `TUNING_BEST_PARAMS` to a common JSON path on a filesystem that supports file locks and atomic rename.

For an optional audit or to fill a missing entry from a prior sweep, run this in the review window.

```bash
python -m tuning.report "${CFG:?}" "${SWEEP_ID:?}"
```

The audit rechecks scores from stored evaluation curves and writes `results/tuning/epymarl-<id>.json`. It preserves existing entries in `best_params.json`. Add `--final-seeds` followed by your chosen final seeds to check independence and print the final training commands. Review those separately before starting them.

## Recover a sweep started outside tmux

If a laptop disconnect could interrupt live work, keep the existing terminals connected. In a **separate** remote shell with the environment loaded, set `SWEEP_ID` to the current short ID and pause new assignments.

```bash
python -m wandb sweep --pause "${WANDB_ENTITY:?}/Marginal-Rewards/${SWEEP_ID:?}"
```

1. Verify **PAUSED** in W&B. [Pausing](https://community.wandb.ai/t/hp-sweep-correct-way-to-stop-a-specific-agent-and-not-the-entire-sweep/1173) allows active pairs to finish. It does not checkpoint them. Keep the connection open until every active pair has finished or pruned and its parent has exited.
2. Check the old agent terminals. Stop only idle agents still waiting for assignments. Confirm no old agents are polling before resuming.
3. Use the same checkout, revision, YAML and storage. Follow [steps 1 and 2](README.md), **skip step 3** and use the existing ID in step 4. Resume once in the review window with the command below, then launch replacement agents using step 5.

```bash
python -m wandb sweep --resume "${WANDB_ENTITY:?}/Marginal-Rewards/${SWEEP_ID:?}"
```

If a seed failed or a trial was interrupted, preserve the logs and study for review. Resuming assignments cannot restore a partially trained pair.

## Prepare a new sweep

`tuning.prepare` generates a local YAML. If a matching file already exists, use the [launch checklist](README.md).

Review [protocol.yaml](protocol.yaml), the [algorithm preset](algorithms/), the [family preset](environments/) and [machine profiles](machines.yaml). The example below shows how the A4000 Dropout YAML was generated. For a new sweep, replace `mappo` and `vmas_dropout` with the preset filenames without `.yaml`, then enter the machine name, full reference horizon, two seeds and configuration count directly.

```bash
python -m tuning.prepare mappo vmas_dropout --machine a4000 \
  --horizon 5000000 --seeds 1000 2000 --count 15
```

Here `--count 15` sets the budget for the whole sweep. The default output is `tuning/sweeps/<algorithm>_<family>.yaml`. If that path contains different settings, choose a new path with `--output tuning/sweeps/my_sweep.yaml`. In step 2 of the [launch checklist](README.md), set `CFG` to the path printed by `prepare`.

- Choose the representative task, T, configuration count (10 or 15) and tuning seeds before comparing algorithms. Match these within each family. Pass `--compare other.yaml` to verification to compare the task, evaluation settings, seeds and budget.
- Reuse the same seed pair across configurations. Reserve disjoint blocks of ten seeds for independent runs because subprocess worker i uses seed + i. Keep final seeds independent of tuning. Once you know the final seeds, add `--final-seeds` followed by those seeds to the step 2 verification command.
- T must be divisible by 40. Each interval must fit a full rollout. Review schedules tied to T or absolute steps. Learners retain the full reference T during tuning.
- For a new family, declare its task options in an EPyMARL environment config, supply the environment preset and add the algorithm's family entry. Document schedule behavior. Family-specific fixed and search entries override algorithm settings. Keep fixed and tuned fields disjoint.

### Jumanji Cleaner

On TITAN, follow the [launch checklist](README.md) with
`CFG=tuning/sweeps/mappo_jumanji_cleaner_10x10x10a.yaml`. Tuning and final
training use the [same task](../docs/reproduction.md#jumanji-cleaner)
with fresh mazes. Keep `--env-config=jumanji_cleaner_10x10x10a` and omit
`env_args` overrides and `test_seed`.

### POGEMA Lifelong Random

For the paper, follow the [launch checklist](README.md) on Europa with
`CFG=tuning/sweeps/mappo_pogema_lifelong_random_8.yaml`. Tune once on 8 agents
at T = 10M. Use the winning `tuning.report --final-seeds` commands for final
training on 8, 16 and 32 agents, changing only `--env-config` to the matching
shared preset for each task. Keep the other command arguments, including
`target_update_interval_or_tau=0.01`.

For a new sweep, choose `pogema_lifelong_random_8`, `pogema_lifelong_random_16` or `pogema_lifelong_random_32` for both the family and `--env-config`. Each uses MAPPO’s general `mappo` preset and needs no `env_args` overrides. Agree on the host, two tuning seeds, budget and full T first. T must be divisible by 40 and at least 102,400 steps so each interval fits a 10 × 256 rollout.

```bash
python -m tuning.prepare mappo "$TASK" --machine "$HOST" \
  --horizon "$T" --seeds "$S1" "$S2" --count "$COUNT"
python -m tuning.verify "tuning/sweeps/mappo_${TASK}.yaml"
```

Every checkpoint, method and training seed uses the same 100 evaluation cases within a phase. In batch `b`, worker `w` uses `test_seed + 10*b + w` (zero-based) for the map, starts and goal sequence. Verification checks that all three seed ranges are disjoint.

| Use | Evaluation seeds | Episodes |
| --- | --- | --- |
| Tuning | 0–99 | 100 |
| Final training | 1,000,000–1,000,099 | 100 |
| Reserved for optional end-of-training evaluation | 2,000,000–2,000,999 | 1,000 |

The reserved cases are excluded from tuning, selection and periodic evaluation. If you plan to evaluate the final policy later, arrange to save the last update before starting final training. The default 5M save interval misses it at T = 10M with 2,560-step rollouts.

Training draws fresh scenarios independently. Episode `j` uses `(seed + 1) * 2**30 + j`, where `j = t_env // 256 + worker_index` at reset. Keep the same run seeds across tuning configurations and reserve separate final run seeds. Score original team return (`test_return_mean`).

Use the same `test_seed` for checkpoint evaluation as for the run being checked. MAPPO still samples actions. Each evaluation resets the policy RNG to `test_seed` and restores the training RNG afterwards. Keep the device and batch size fixed when reproducing action draws. Agents receive their next seeded goal when they make a delivery, so delivery times can differ across policies.

`test_pogema_deliveries_per_agent_mean` divides team deliveries by the agent count. `test_pogema_avg_throughput_mean` divides them by 256.

POGEMA has no exact marginal or difference reward oracle yet. A future oracle must resolve soft collisions from the sampled joint actions and pre-step state, score deliveries against the old goals and use the recorded policy probabilities. Verify both expectations against exhaustive native calls on small grids before scaling up.

## Storage and placement

| Mode | Setup |
| --- | --- |
| `--machine` | All agents and reporting share a journal on one machine. Use the same local filesystem and directory, default `results/tuning`. Set `TUNING_JOURNAL_DIR` if the checkout uses network storage. |
| `--distributed` | Replace `--machine` and its value with this flag. Share one private PostgreSQL database through `TUNING_STORAGE_URL`. Create the sweep once, then use the same ID and YAML on each participating host. |

Each device entry corresponds to one agent and two simultaneous seeds. A family override in `devices_by_family` takes precedence. An integer selects a GPU, `cpu` forces CPU, and `null` inherits the shell's GPU visibility. Check for overlapping allocations and compare aggregate throughput, evaluation time, memory use and waiting between seeds before increasing concurrency.

## Scoring and failures

Each seed evaluates 100 episodes at step zero and every T/40, in batches of 10. The seed runs log `test_return_mean`. Each parent links its two seeds and records decisions. Only parents count toward the W&B cap.

The paired score averages the two unsmoothed original team return AUCs, integrated by trapezoids against actual environment steps. At a cutoff crossed by a rollout, hold the last eligible return to the cutoff. Recompute prefixes from raw observations. Divide the area by the cutoff for time-average return.

At T/8 and T/4 both seeds wait for an Optuna Hyperband decision (resources 1–4, reduction factor 2). Bracket and arrival order affect pruning. Promoted pairs continue in memory up to T/2. Only pairs that finish publish `final_mean_auc`. Highest final mean AUC wins, with ties resolved by lower trial number. Transfer the winning settings within the family. Final commands restore the usual saving default, use the 41-point schedule through T and disable pruning.

A seed failure ends the pair. The idle timeout defaults to 14,400 seconds between evaluations per active seed, adjustable with `TUNING_IDLE_SECONDS`. Failed and stranded attempts occupy slots. Investigate any `INCOMPLETE` report or W&B upload discrepancy before selecting a winner. Never delete or silently replace attempts. Use a fresh sweep after an unrecoverable failure.

## Offline tests and short checks

```bash
python -m pytest -q tests/test_run_control.py tests/test_tuning_*.py tests/test_wandb_grouping.py
```

Tests use stubs and synthetic scores. For PostgreSQL, set `TUNING_TEST_POSTGRES_URL` to a disposable test database with separate credentials. Qualify new backends with a separate short sweep, disposable seeds and a fresh ID. Use a reference horizon of at least 40 × batch size × episode limit. Add `--count 1` to each test agent to run a single pair. Check child grouping, scores, termination, resource use and shared connectivity. Partial checks stay `INCOMPLETE`. Stop the disposable sweep after its agents exit. Record actual training steps and the number of pairs reaching T/2 for paper runs.
