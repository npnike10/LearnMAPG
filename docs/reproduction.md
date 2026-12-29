# Reproducing experiments, analyses and figures

Run commands from the repository root with the relevant dependencies installed.
Analysis scripts live in `scripts/analysis/`.

## Learned DAE-MAPPO tuning

The [eight DAE-MAPPO sweeps](../tuning/batch.dae_mappo.yaml) use MAPPO's
tasks, full reference horizons, evaluation schedules, 15 configurations and
training seeds 1000 and 2000. Selection uses mean original team return AUC.
The [search space](../tuning/algorithms/dae_mappo.yaml) adds independent
continuous uniform sampling of `dae_beta` on [0, 1] to MAPPO's four parameters.
The actor, critic and both recurrent reward models share each sampled learning
rate. At offset k starting from zero, the difference reward has weight
β^(k+1) in the target. This weight depends only on the offset within the
target window. Both models train from the first rollout.

## Learned DRMAPPO tuning

The [eight DRMAPPO sweeps](../tuning/batch.drmappo.yaml) match MAPPO's
representative tasks, horizons, evaluation schedules, 15 configurations per task
and training seeds 1000 and 2000. Each algorithm is tuned independently.
Selection uses mean original team return AUC across seeds.

The [search space](../tuning/algorithms/drmappo.yaml) adds an independent
log-uniform reward learning rate `lr_R` from 0.0001 to 0.005 to MAPPO's four
parameters. This range includes our default of 0.0005 and the 0.0025 used
for Dr.ReinforceR in [Castellini et al., Table 1](https://arxiv.org/pdf/2012.11258#page=24).
Our PPO adaptation uses Adam for the reward model. The
[original implementation](https://github.com/opocaj92/Difference-Rewards-Policy-Gradients/blob/8a8fdbed176bcab2cde0f02d26ee04f4d9d0baff/src/learners/drreinforcer_learner.py#L21)
uses RMSprop. The model predicts standardized immediate team reward from
state and joint action. It updates from the first batch with no warmup or freezing.

## Jumanji Cleaner

The [shared task](../src/config/envs/jumanji_cleaner_10x10x10a.yaml) uses
`Cleaner-v0` with 10 agents on a 10×10 maze and a 100-step limit
(`clean-10x10x10a`). Each agent sees dirty tiles, walls, occupancy counts,
its own location and elapsed time as a fraction of the limit. The centralized
state omits the individual location channel. Jumanji masks invalid moves
among the four cardinal directions. Its native terminal signal, including
the deadline, stops bootstrapping.

Each step yields one team reward equal to the number of distinct tiles
newly cleaned minus 0.5. We use this scalar once. The generic
`reward_scalarisation=sum` setting has no effect on Cleaner.
Training and evaluation draw fresh mazes from the same advancing sequence
for each of the ten parallel environments.

The [MAPPO sweep](../tuning/sweeps/mappo_jumanji_cleaner_10x10x10a.yaml)
pairs seeds 1000 and 2000 for 15 configurations. We evaluate 100 episodes
initially and every 500,000 training steps for a 20M-step reference horizon.
Hyperband compares the mean across seeds of the trapezoidal area under
`test_return_mean` at 2.5M and 5M steps. Selection uses the same score at 10M.

## JaxMARL SMAX

Use the [SMAX example](../README.md#experiments-in-jaxmarl-smax) and
[pinned CPU dependencies](../requirements-smax.txt). The [config](../src/config/envs/smax.yaml)
follows [Mava’s heuristic opponent settings](https://github.com/instadeepai/Mava/blob/9f67e612654ecb7b7d45ff8052ce9ccfc6c68d93/mava/configs/env/smax.yaml).
[Native scenarios](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/smax/smax_env.py#L57-L121)
include fixed rosters (`2s3z`), unequal teams (`5m_vs_6m`) and randomized
battles (`smacv2_5_units`). Even fixed rosters have random spawn offsets.
Training and evaluation share an advancing sequence of battles per world,
keyed by the run seed, world index and episode index.

Allies use native `unit_list` observations and discrete action masks.
Centralized critics receive `world_state`. Dead allies can only stop.
Each decision advances eight simulation ticks. The 100-decision deadline
ends the battle with no bootstrap. The team earns the mean fraction of enemy
health removed plus a win bonus of 1. EPyMARL records this reward once
regardless of `reward_scalarisation`. Evaluation logs mean team return
(`test_return_mean`) and the fraction of battles won (`test_battle_won_mean`).
Winning requires eliminating all enemies with at least one surviving ally,
including on the last step.

For [MAPPO tuning](../tuning/REFERENCE.md#jaxmarl-smax), use `smacv2_5_units`
at a reference horizon of 10M environment steps. Select by original team
return AUC and report evaluation win rate separately. Transfer the same
hyperparameters to `smacv2_10_units` and `smacv2_20_units` for final runs.

Check replay memory on large maps. On `27m_vs_30m`, QMIX’s default 5,000-episode
buffer alone needs about 42 GiB. Exact reward oracles are currently unsupported.

## POGEMA Lifelong Random

We use teams of 8, 16 or 32 agents on 21×21 grids. The official POGEMA Toolbox
Random generator places 88 obstacles per map at a requested density of 0.2.
POGEMA samples the starting positions and goals. Each agent observes an 11×11
window of obstacles and agents, plus its own position and goal relative to its
starting position (POMAPF, radius 5). The centralized critic receives the full
obstacle map and the normalized coordinates of all agents and their current goals.

Agents can wait or attempt a move in any of the four cardinal directions.
POGEMA resolves collisions using its native soft rule. We retain the sampled
actions for learning, including blocked moves. An agent earns 1 when it reaches
its goal and 0 otherwise. POGEMA immediately assigns a new goal after each
delivery (`on_target=restart`). We sum individual rewards without shaping or
pathfinding guidance. Episodes truncate after 256 steps. We retain the final
reward and bootstrap from the successor state.

Each training episode uses a fresh map. For each team size, all methods,
configurations and training seeds share the same 100 evaluation scenarios
at every checkpoint within a phase.
Each scenario seed determines the map, starts and per-agent goal sequences.
We measure mean team deliveries per episode (`test_return_mean`). Dividing by
team size gives deliveries per agent, and dividing by 256 gives team throughput
per step.

| Evaluation | Scenario seeds |
| --- | --- |
| Tuning | 0–99 |
| Final training | 1,000,000–1,000,099 |
| Reserved for optional final-policy evaluation only | 2,000,000–2,000,999 |

### Reproduction details

- Follow the [installation and usage example](../README.md#experiments-in-pogema) with the pinned [simulator](../requirements-pogema.txt) and [Toolbox](../requirements-pogema-toolbox.txt). Use `--env-config` with [`pogema_lifelong_random_8`](../src/config/envs/pogema_lifelong_random_8.yaml), [`pogema_lifelong_random_16`](../src/config/envs/pogema_lifelong_random_16.yaml) or [`pogema_lifelong_random_32`](../src/config/envs/pogema_lifelong_random_32.yaml).
- Training episode `j` uses `(seed + 1) * 2**30 + j`, counting from zero across workers. Evaluation episode `i` uses `test_seed + i`, starting again at zero each checkpoint. MAPPO samples actions during evaluation. Each evaluation seeds the policy with `test_seed` and restores the training random state afterwards. Keep device and batch size fixed to reproduce those draws.
- The [MAPPO tuning protocol](../tuning/sweeps/mappo_pogema_lifelong_random_8.yaml) selects hyperparameters on 8 agents for reuse across all three team sizes. Preserve the [fixed settings](../tuning/REFERENCE.md#pogema-lifelong-random), including `target_update_interval_or_tau=0.01`, alongside the selected values.
- Check [simulator parity](../tests/test_pogema_toolbox.py), [evaluation and checkpoint behavior](../tests/test_pogema_evaluation.py) and [tuning and final configurations](../tests/test_tuning_pogema.py) with `python -m pytest -q tests/test_pogema_toolbox.py tests/test_pogema_evaluation.py tests/test_tuning_pogema.py`.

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
