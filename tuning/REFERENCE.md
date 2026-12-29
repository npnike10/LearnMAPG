# Tuning reference

[Launch checklist](README.md)

## One-time setup

Use Bash, Git, tmux and flock on Linux. Start from the main checkout in a working
EPyMARL environment with Python 3.11+ (on TITAN, `conda activate dissc`). On a fresh clone,
`cp -n local.env.example local.env`, set `WANDB_ENTITY` and keep
`WANDB_PROJECT=Marginal-Rewards`. Use a saved W&B login or set `WANDB_API_KEY`
in this private file. Keep credentials out of Git.

Workspace preparation installs the tuning dependencies once per base Python
and set of requirements in `results/tuning/envs/`. Agents load this environment
and the main checkout's `local.env` automatically. Leave the base Python and its
packages unchanged during training. Use the same committed revision on all
hosts preparing a shared plan.

## Review and launch a batch

In tmux on each host, activate the base environment. Replace `a4000` with
`titan`, `europa` or `omen` as appropriate. Prepare once and review each printed
`review.yaml` and the adjacent `sweep.yaml`.

```bash
python -m tuning.launch_batch tuning/batch.dae_mappo.yaml --machine a4000
```

After review, this **creates the W&B sweeps** and starts or queues their agents.
Use it in place of separate W&B and workspace start commands.

```bash
python -m tuning.launch_batch tuning/batch.dae_mappo.yaml --machine a4000 --launch
```

- Rows without `after` start immediately. Each `after` names one already started,
  local, same-task journal workspace with identical device slots. The waiting
  session `queue-<name>` checks every minute. The `tune-<name>` agents start only
  after the old agents exit and the complete study passes verification.
- Detach with Ctrl+b then d. Reconnect with `tmux attach -t queue-<name>` or
  `tmux attach -t tune-<name>`. Check `tmux ls`, `python -m tuning.workspace status`
  and the workspace's `queue.log`. A host reboot ends tmux sessions.
- An incomplete predecessor stops the handover for review. The same launch
  command skips started sweeps, reuses saved IDs and can rearm a stopped waiter.
  An empty `batch.id` means creation was unconfirmed. Check W&B before any
  recovery. Never submit a second sweep for the same workspace.

## Multiple sweeps

For the [learned DRMAPPO batch](batch.drmappo.yaml), run the [checklist](README.md)
on TITAN, Europa and OMEN. The [preset](algorithms/drmappo.yaml) adds an independent
reward learning rate (`lr_R`) to the four MAPPO search parameters. Only the batch
plan specifies the CPU and GPU split. Check memory and load before each start.

Use [batch.example.yaml](batch.example.yaml) as a template. Keep the same plan
on all hosts and run the [checklist](README.md) with each host's own
`--machine`. Every row is validated. Only local rows get worktrees. No host
controls another. Use one W&B sweep ID per algorithm and family. Keep the
same ID when restarting any of its agents.

- Each row picks a family and machine. Use a top-level `algorithm` or specify one per row.
  The default YAML is `tuning/sweeps/<algorithm>_<family>.yaml`. A `config` path
  selects another reviewed file. Changing the machine for local storage
  regenerates the machine setting and protocol ID for review.
- After adding an algorithm's reviewed presets, set `algorithm` to its name and
  `match: mappo` to reuse MAPPO's task, horizon, seeds, budget and evaluation
  schedule. The new method supplies its own fixed and tuned settings.
  For one sweep use `--match mappo`. A missing preset or mismatched task stops preparation.
- Each device runs one agent with two concurrent seeds. For example,
  `devices: [0, 1]` selects two GPUs and `devices: [cpu, cpu]` starts two CPU pairs.
  Repeating a GPU shares it. Omit devices for [machine defaults](machines.yaml).
  Review thermal slowdown, live agents and total planned load. To adjust devices
  before assigning an ID, edit the plan and repeat preparation.
- `python -m tuning.workspace status` shows local CPU, memory, GPU data when
  available, and estimated steps/s per active seed from recent log timestamps.
  Rates include any evaluation time in the window. Planned counts include
  open workspaces and detected unmanaged agents. Hardware capacity remains
  a decision for the operator.

### Start and reconnect

Open `review.yaml` in your editor for the verified settings, search ranges,
evaluation and pruning steps, and the agent and seed counts on this host.
The `overrides` section compares EPyMARL defaults with the settings used.
An `inherit` device keeps the shell's GPU visibility. To change the allocation,
update the plan and prepare again before starting. The review is for reading only.
W&B receives `sweep.yaml`. Older workspaces keep their original `review.txt`.

After you review and create the sweep, run the printed command, for example
`python -m tuning.workspace start mappo_vmas_sampling YOUR_ID`.
It checks the W&B configuration and devices, then opens session
`tune-mappo_vmas_sampling`. Inside tmux use
`tmux switch-client -t tune-mappo_vmas_sampling`. Outside tmux use
`tmux attach -t tune-mappo_vmas_sampling`. Press `Ctrl+b`, then `w` for windows.

If a device check fails before launch, adjust the devices and repeat preparation.
Reuse the existing W&B ID with `start`. Skip the creation command.

If a launch was interrupted, inspect the windows, status and W&B first.
`python -m tuning.workspace agents mappo_vmas_sampling YOUR_ID` checks the
already assigned ID and prints recovery commands without changing the assignment.
Only run missing slots. A failed or incomplete trial requires review.

### Storage and cleanup

Each prepared sweep runs on a detached Git revision under `results-worktrees/`.
Keep using the main checkout for updates and commands. It owns `wandb/`,
`results/sacred/`, and `results/tuning/` including journals, the winners index
and `workspaces/<name>-<suffix>/` with the exact YAML, verification output,
revision and device assignments. All paths are local to the host.

The next `batch` checks completed studies and removes their temporary code.
It skips busy, changed, incomplete and unmanaged worktrees. A repeated plan
keeps active IDs and skips archived matches. Use a new `name` or `--name`
for a deliberate retune. To clean up after the last batch, run
`python -m tuning.workspace clean --finished` or target a single workspace
with `python -m tuning.workspace clean mappo_vmas_sampling`.
Only for an abandoned workspace after review, add `--incomplete`. This keeps
the data and still refuses active jobs or local edits.

## Direct launch without workspaces

For an existing, unmanaged checkout, leave the code and environment unchanged
while jobs run. Between sweeps use `bash tuning/setup.sh`. In the review
window run `source results/tuning/venv/bin/activate` and `source local.env`.
Set `CFG` to a reviewed YAML and run `python -m tuning.verify "$CFG"`.
After review, run the printed W&B creation command once. Set `SWEEP_ID` to
the returned ID. Run `python -m tuning.verify "$CFG" --sweep-id "$SWEEP_ID"`.
Open a new tmux window per printed agent, change to the same checkout, source
the venv and local.env again, then run that agent line once.

## What to check before launch

- Confirm the Git revision, W&B team, `Marginal-Rewards` project, machine, GPUs and storage.
- Review the task, horizon, evaluations, seeds, budget, search space and fixed settings. Resolve any mismatch before creating the sweep.
- Save the YAML path, Git revision and short sweep ID together. Keep the pinned worktree, environment and storage unchanged while the sweep runs.
- For production, omit `--count` on the agent. Agents keep requesting configurations until the sweep ends. With `run_cap: 15`, they share 15 configurations total. Each configuration trains two seeds together.

## Report the winner

The last agent records the first winner per algorithm and family in
`results/tuning/best_params.json` after all trials finish or prune. When
`tuning/sweeps/<algorithm>_<family>.yaml` exists, the task, budget and seeds
must match it for automatic recording. Hosts and storage may differ.
Later sweeps leave the selection intact. Every study retains its own scores.

The file is local to the finishing machine. For direct launches outside managed workspaces,
`TUNING_BEST_PARAMS` can select a different JSON path on a filesystem that supports file locks and atomic rename.

For an optional audit use the original revision, the setup environment and
the saved YAML. From the main checkout select the matching workspace folder
under `results/tuning/workspaces/`, set `CFG` to its `sweep.yaml`, set
`SWEEP_ID` to the short ID, and activate its recorded venv. Then run

```bash
python -m tuning.report "${CFG:?}" "${SWEEP_ID:?}"
```

The audit rechecks scores from stored evaluation curves and writes `results/tuning/epymarl-<id>.json`.
For a deliberate retune, verify the ID and settings, then add `--replace-best` to select that completed sweep in `best_params.json`, even if its budget changed.
Add `--final-seeds` followed by your chosen final seeds to check independence and print the final training commands. Review those separately before starting them.

## Recover a sweep started outside tmux

If a laptop disconnect could interrupt live work, keep the existing terminals connected. In a **separate** remote shell with the environment loaded, set `SWEEP_ID` to the current short ID and pause new assignments.

```bash
python -m wandb sweep --pause "${WANDB_ENTITY:?}/Marginal-Rewards/${SWEEP_ID:?}"
```

1. Verify **PAUSED** in W&B. [Pausing](https://community.wandb.ai/t/hp-sweep-correct-way-to-stop-a-specific-agent-and-not-the-entire-sweep/1173) allows active pairs to finish. It does not checkpoint them. Keep the connection open until every active pair has finished or pruned and its parent has exited.
2. Check the old agent terminals. Stop only idle agents still waiting for assignments. Confirm no old agents are polling before resuming.
3. Use the same checkout, revision, YAML and storage. Use the [direct launch instructions](#direct-launch-without-workspaces) with the existing ID. Skip creation. Resume once in the review window with the command below, then launch replacement agents.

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

Here `--count 15` sets the budget for the whole sweep. The default output is `tuning/sweeps/<algorithm>_<family>.yaml`. If that path contains different settings, choose a new path with `--output tuning/sweeps/my_sweep.yaml`. Pass a custom path to the [launch checklist](README.md) using `--config PATH`.

- Choose the representative task, T, configuration count (10 or 15) and tuning seeds before comparing algorithms. Match these within each family. Pass `--compare other.yaml` to verification to compare the task, evaluation settings, seeds and budget.
- Reuse the same seed pair across configurations. Reserve disjoint blocks of ten seeds for independent runs because subprocess worker i uses seed + i. Keep final seeds independent of tuning. Once you know the final seeds, run `python -m tuning.verify "$CFG" --final-seeds` followed by those seeds.
- T must be divisible by 40. Each interval must fit a full rollout. Review schedules tied to T or absolute steps. Learners retain the full reference T during tuning.
- For a new family, declare its task options in an EPyMARL environment config, supply the environment preset and add the algorithm's family entry. Document schedule behavior. Family-specific fixed and search entries override algorithm settings. Keep fixed and tuned fields disjoint.

### JaxMARL SMAX

On TITAN use `python -m tuning.workspace mappo smax --machine titan` in the
[launch checklist](README.md). The [sweep](sweeps/mappo_smax.yaml) uses
five CPU agents by default. Review current load before starting.

Tune on `smacv2_5_units` with [HeuristicEnemySMAX defaults](../src/config/envs/smax.yaml)
and a native limit of 100 decisions. Evaluate 100 battles every 250,000 steps
from step zero. Rank by original team return AUC. Each seed also logs
`test_battle_won_mean` as the fraction of battles won.

For the 10M-step final runs, use the [winner report](#report-the-winner) with
fresh seeds. Keep `--env-config=smax` and the selected settings. For transfer,
replace the existing `env_args.map_name=smacv2_5_units` argument with
`env_args.map_name=smacv2_10_units` or `env_args.map_name=smacv2_20_units`.

### Jumanji Cleaner

On TITAN, follow the [launch checklist](README.md) with
`python -m tuning.workspace mappo jumanji_cleaner_10x10x10a --machine titan`. Tuning and final
training use the [same task](../docs/reproduction.md#jumanji-cleaner)
with fresh mazes. Keep `--env-config=jumanji_cleaner_10x10x10a` and omit
`env_args` overrides and `test_seed`.

### POGEMA Lifelong Random

For the paper, follow the [launch checklist](README.md) on Europa with
`python -m tuning.workspace mappo pogema_lifelong_random_8 --machine europa`. Tune once on 8 agents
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
| `--machine` | All agents and reporting share a journal on one machine. Use a local filesystem for `results/tuning`. Direct launches can override this path with `TUNING_JOURNAL_DIR`. |
| `--distributed` | Replace `--machine` and its value with this flag. Export the same private PostgreSQL `TUNING_STORAGE_URL` in each host's `local.env`. Create the sweep once, then use the same ID and YAML on each participating host. |

Distributed launches check database login and reject read-only sessions before requesting a configuration. Use the same database and ensure the role can create and update Optuna tables.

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
