# Paper tuning with W&B, Optuna and tmux

Use **one remote tmux session per sweep on each participating host**, with a review window and one window per agent. You create every sweep and launch every agent manually. Preparing, verifying and reporting run offline.

## Quick start with a prepared YAML

**If a matching YAML is already in [tuning/sweeps/](sweeps/), skip `tuning.prepare`.** A fresh clone includes both MAPPO sweeps for A4000, Dropout and Dispersion. You create the W&B sweep in step 2.

### 1. Start tmux on the training machine

SSH into the machine, then run these commands in its terminal. Adjust the checkout path if needed. Use a different session name for each sweep, for example `tune-a` and `tune-b`.

```bash
cd ~/LearnMAPG
tmux new-session -s tune-a -n review -c "$PWD"
```

If the session already exists, [reattach](#4-detach-and-reconnect) and check its windows before starting anything else. Starting tmux on your laptop only protects the local shell. An agent already running outside tmux stays outside it.

In the new **review** window, run the following. For a fresh machine, first complete [one-time setup](#one-time-setup).

```bash
source results/tuning/venv/bin/activate
source local.env
tmux display-message -p 'Session #S, window #W'
git status --short --branch
git rev-parse --short HEAD
ls -1 tuning/sweeps/
```

### 2. Review the YAML and create the W&B sweep once

Choose one production YAML from the list above. Use [Prepare a new sweep](#prepare-a-new-sweep) only if you need a new file or different settings. Files ending in `.example.yaml` are examples.

Run the next command and enter the full relative path at the prompt, for example `tuning/sweeps/mappo_vmas_dropout.yaml`. For Dispersion, use `tuning/sweeps/mappo_vmas_dispersion.yaml` in its own tmux session.

```bash
read -rp 'Sweep YAML path: ' CFG
```

```bash
cat "$CFG"
python -m tuning.verify "$CFG" && echo "Verification passed"
```

Look for **Verification passed** on the last line. If it's missing, resolve the error before continuing. Verification runs offline. Confirm the representative task and its options, machine, reference horizon, evaluation interval, tuning seeds, number of configurations, search distributions, fixed and inherited settings, storage and devices. Check the project is `Marginal-Rewards` and the team is correct. Use `--final-seeds` with all proposed final seeds when known.

**After reviewing**, run the single printed `wandb sweep` command once. Leave `${WANDB_ENTITY:?}` exactly as printed. Bash reads the team from the environment you loaded in step 1. Save the short ID alongside the YAML path and Git revision. If the sweep already exists in W&B, skip creation and use its original ID.

```bash
read -rp 'Short W&B sweep ID: ' SWEEP_ID
```

```bash
python -m tuning.verify "$CFG" --sweep-id "$SWEEP_ID"
```

The last lines give the agent commands with the ID filled in. Check the machine and GPU numbers, especially when sharing a host between sweeps.

### 3. Launch one agent per window

For each selected command, copy the complete line from the review window. Press `Ctrl+b`, release, then `c` to create a new window. Run the following from the repository root in that window.

```bash
source results/tuning/venv/bin/activate
source local.env
tmux display-message -p 'Session #S, window #I'
```

Paste and run **one** agent command. Leave it running. Press `Ctrl+b`, then `w` to select the review window and repeat for the next agent. Each agent trains both seeds together, then takes the next configuration. Omit `--count 1` for production. The sweep cap applies across all agents.

### 4. Detach and reconnect

Confirm the expected parent and seed runs appear in W&B. Press `Ctrl+b`, release, then `d` to detach. Back in the remote shell, run `tmux ls` and confirm your named session is listed. You can disconnect SSH or sleep the laptop. The remote machine must stay running and retain its login sessions and any scheduler allocation.

After reconnecting to the **same host**, use the original session name.

```bash
tmux ls
tmux attach-session -t tune-a
```

Use `Ctrl+b`, then `w` to switch windows. Detaching leaves jobs running. Closing an agent window, typing `exit` or interrupting a running agent can lose the trial. Keep the code, environment, presets and storage unchanged until the sweep finishes.

### 5. Report the winner

Once all agents finish, return to the review window. If you replaced that shell, restore the environment and set `CFG` and `SWEEP_ID` again.

```bash
python -m tuning.report "${CFG:?}" "${SWEEP_ID:?}"
```

The report checks the paired scores and writes `results/tuning/epymarl-<id>.json`. Add `--final-seeds` followed by your chosen final seeds to check independence and print the final training commands. Review those separately before starting them.

## Recover a sweep started outside tmux

If a laptop disconnect could interrupt live work, keep the existing terminals connected. In a **separate** remote shell with the environment loaded, set `SWEEP_ID` to the current short ID and pause new assignments.

```bash
python -m wandb sweep --pause "${WANDB_ENTITY:?}/Marginal-Rewards/${SWEEP_ID:?}"
```

1. Verify **PAUSED** in W&B. [Pausing](https://community.wandb.ai/t/hp-sweep-correct-way-to-stop-a-specific-agent-and-not-the-entire-sweep/1173) allows active pairs to finish. It does not checkpoint them. Keep the connection open until every active pair has finished or pruned and its parent has exited.
2. Check the old agent terminals. Stop only idle agents still waiting for assignments. Confirm no old agents are polling before resuming.
3. Follow steps 1–2 in tmux using the same checkout, revision, YAML, storage and sweep ID. **Skip sweep creation.** In the review window, resume once, then launch replacement agents using step 3.

```bash
python -m wandb sweep --resume "${WANDB_ENTITY:?}/Marginal-Rewards/${SWEEP_ID:?}"
```

If a seed failed or a trial was interrupted, preserve the logs and study for review. Resuming assignments cannot restore a partially trained pair.

## One-time setup

Run from the repository root on Linux with the working EPyMARL environment active. Check that tmux is installed. Use the same Git revision and Optuna version across participating hosts.

```bash
tmux -V
python -m venv --system-site-packages results/tuning/venv
source results/tuning/venv/bin/activate
python -m pip install -r tuning/requirements.txt
```

If `local.env` is missing, copy `local.env.example` to `local.env`. Set `WANDB_ENTITY` and `WANDB_PROJECT=Marginal-Rewards` there to select the destination. Run `source local.env` in the review window and each new agent window.

If `local.env` exports `WANDB_API_KEY` or you already have a saved W&B login on this host, skip login. Otherwise run `python -m wandb login` once under your account on this host. Keep credentials out of Git. Editing training defaults changes the protocol ID.

## Prepare a new sweep

`tuning.prepare` generates a local YAML. If a matching file already exists, [go straight to step 2](#2-review-the-yaml-and-create-the-wb-sweep-once).

Review [protocol.yaml](protocol.yaml), the [algorithm preset](algorithms/), the [family preset](environments/) and [machine profiles](machines.yaml). The example below shows how the A4000 Dropout YAML was generated. For a new sweep, replace `mappo` and `vmas_dropout` with the preset filenames without `.yaml`, then enter the machine name, full reference horizon, two seeds and configuration count directly.

```bash
python -m tuning.prepare mappo vmas_dropout --machine a4000 \
  --horizon 5000000 --seeds 1000 2000 --count 15
```

The default output is `tuning/sweeps/<algorithm>_<family>.yaml`. If that path contains different settings, choose a new path with `--output tuning/sweeps/my_sweep.yaml`. Return to step 2 and enter the path printed by `prepare`.

- Choose the representative task, T, configuration count (10 or 15) and tuning seeds before comparing algorithms. Match these within each family. Pass `--compare other.yaml` to verification to compare the task, evaluation settings, seeds and budget.
- Reuse the same seed pair across configurations. Reserve disjoint blocks of ten seeds for independent runs because subprocess worker i uses seed + i. Keep final seeds independent of tuning.
- T must be divisible by 40. Each interval must fit a full rollout. Review schedules tied to T or absolute steps. Learners retain the full reference T during tuning.
- For a new family, declare its task options in an EPyMARL environment config, supply the environment preset and add the algorithm's family entry. Document schedule behavior. Family-specific fixed and search entries override algorithm settings. Keep fixed and tuned fields disjoint.

### Storage and placement

| Mode | Setup |
| --- | --- |
| `--machine` | All agents and reporting share a journal on one machine. Use the same local filesystem and directory, default `results/tuning`. Set `TUNING_JOURNAL_DIR` if the checkout uses network storage. |
| `--distributed` | Replace `--machine` and its value with this flag. Share one private PostgreSQL database through `TUNING_STORAGE_URL`. Create the sweep once, then use the same ID and YAML on each participating host. |

Each device entry corresponds to one agent and two simultaneous seeds. A family override in `devices_by_family` takes precedence. An integer selects a GPU, `cpu` forces CPU, and `null` inherits the shell's GPU visibility. Check for overlapping allocations and compare aggregate throughput, evaluation time, memory use and waiting between seeds before increasing concurrency.

### Scoring and failures

Each seed evaluates 100 episodes at step zero and every T/40, in batches of 10. The seed runs log `test_return_mean`. Each parent links its two seeds and records decisions. Only parents count toward the W&B cap.

The paired score averages the two unsmoothed original team return AUCs, integrated by trapezoids against actual environment steps. At a cutoff crossed by a rollout, hold the last eligible return to the cutoff. Recompute prefixes from raw observations. Divide the area by the cutoff for time-average return.

At T/8 and T/4 both seeds wait for an Optuna Hyperband decision (resources 1–4, reduction factor 2). Bracket and arrival order affect pruning. Promoted pairs continue in memory up to T/2. Only pairs that finish publish `final_mean_auc`. Highest final mean AUC wins, with ties resolved by lower trial number. Transfer the winning settings within the family. Final commands restore the usual saving default, use the 41-point schedule through T and disable pruning.

A seed failure ends the pair. The idle timeout defaults to 14,400 seconds between evaluations per active seed, adjustable with `TUNING_IDLE_SECONDS`. Failed and stranded attempts occupy slots. Investigate any `INCOMPLETE` report or W&B upload discrepancy before selecting a winner. Never delete or silently replace attempts. Use a fresh sweep after an unrecoverable failure.

### Offline tests and short checks

```bash
python -m pytest -q tests/test_run_control.py tests/test_tuning_*.py tests/test_wandb_grouping.py
```

Tests use stubs and synthetic scores. For PostgreSQL, set `TUNING_TEST_POSTGRES_URL` to a disposable test database with separate credentials. Qualify new backends with a separate short sweep, disposable seeds and a fresh ID. Use a reference horizon of at least 40 × batch size × episode limit. Add `--count 1` to each test agent to run a single pair. Check child grouping, scores, termination, resource use and shared connectivity. Partial checks stay `INCOMPLETE`. Stop the disposable sweep after its agents exit. Record actual training steps and the number of pairs reaching T/2 for paper runs.
