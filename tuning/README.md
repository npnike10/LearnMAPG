# Launch a tuning sweep

[First-time setup](REFERENCE.md#one-time-setup) · [Prepare a new YAML](REFERENCE.md#prepare-a-new-sweep) · [Report results](REFERENCE.md#report-the-winner) · [Recovery](REFERENCE.md#recover-a-sweep-started-outside-tmux)

On a new checkout or after dependency changes, activate your EPyMARL environment, run `bash tuning/setup.sh` and set `WANDB_ENTITY` in `local.env`.

### 1. Start tmux on the training machine
Choose a unique session name.

```bash
cd ~/LearnMAPG
tmux new -s tune-dispersion -n review -c "$PWD"
```

### 2. In `review`, choose your [YAML](sweeps/) and verify

```bash
source results/tuning/venv/bin/activate
source local.env
CFG=tuning/sweeps/mappo_vmas_dispersion.yaml
cat "$CFG"
python -m tuning.verify "$CFG" && echo "Verification passed"
```

### 3. Create the sweep once
Wait for **Verification passed** and [review settings](REFERENCE.md#what-to-check-before-launch). Already have an ID? Skip to step 4.

```bash
python -m wandb sweep --entity "${WANDB_ENTITY:?}" --project Marginal-Rewards "${CFG:?}"
```

### 4. Print the agent commands
Replace `YOUR_ID` with the ID after `/sweeps/` in the W&B link.

```bash
SWEEP_ID=YOUR_ID
python -m tuning.verify "$CFG" --sweep-id "$SWEEP_ID" | grep 'wandb agent '
```

### 5. Start each agent in its own window
Copy one command for this machine. Press `Ctrl+b`, then `c`. Run these in the new window.

```bash
cd ~/LearnMAPG
source results/tuning/venv/bin/activate
source local.env
```

Run each printed line once, even if the commands are identical. Use `Ctrl+b`, then `w` to return to `review`. Repeat for each remaining agent.

### 6. Detach
Once agents are running, press `Ctrl+b`, then `d`. For another sweep, repeat with a new name, YAML and ID.

Reconnect with `tmux attach -t tune-dispersion`.

**Best parameters** are saved automatically in `results/tuning/best_params.json` by algorithm and environment family when the sweep finishes.
