# Run tuning sweeps

**For the [DAE-MAPPO batch](batch.dae_mappo.yaml)** use [the batch commands](REFERENCE.md#review-and-launch-a-batch) on each host. One manual launch starts or queues that host's reviewed sweeps.

**1. On each training host**, use your main checkout. Start a review session once.

```bash
cd ~/LearnMAPG
tmux new -s tuning -n review -c "$PWD"
```

**2. Activate your EPyMARL environment** and set `WANDB_ENTITY` in [local.env](REFERENCE.md#one-time-setup). Choose **one** preparation command.

```bash
# One sweep from tuning/sweeps/mappo_vmas_sampling.yaml
python -m tuning.workspace mappo vmas_sampling --machine titan --devices 0 1

# Or this host's learned DRMAPPO sweeps (use titan, europa or omen)
python -m tuning.workspace batch tuning/batch.drmappo.yaml --machine titan
```

**3. Review** the device load and open each printed `review.yaml` in your editor. W&B uses the adjacent `sweep.yaml`. Preparation starts nothing.

**4. Create and start each sweep yourself.** Run its printed W&B command once, including the parentheses. Paste the short ID from the W&B link into the printed `start` command. It opens one tmux window per agent in a new session.

**5. Monitor.** Use `python -m tuning.workspace status`. Press `Ctrl+b`, then `d` to detach. Reconnect with `tmux attach -t tuning` or the printed sweep session name.

**Results** land in your main checkout, including `results/tuning/best_params.json`. The next batch removes verified, idle, clean worktrees. After the last batch run `python -m tuning.workspace clean --finished`.

[Batch plans, cleanup and recovery](REFERENCE.md#multiple-sweeps) · [New YAML](REFERENCE.md#prepare-a-new-sweep) · [Report a winner](REFERENCE.md#report-the-winner)
