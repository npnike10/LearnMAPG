# LearnMAA2C-Neural-GT

This separate, on-policy learner learns shared agent-conditioned potentials using a learnability-ratio objective. [The mathematical specification](LEARNMAA2C_NEURAL_EXPECTATIONS.md) provides the source equations, variance derivation, estimators, gradients, and accepted approximations.

| Variant | Configuration | Dynamics/expectations |
|---|---|---|
| A | `learnmaa2c_gt_stage_gate_mmdp` | Existing exact GEP, unchanged |
| C | `learnmaa2c_neural_gt_stage_gate_mmdp_exact` | Neural potential, exact StageGate moments |
| D | `learnmaa2c_neural_gt_stage_gate_mmdp`, `learnmaa2c_neural_gt_lbf`, `learnmaa2c_neural_gt_rware` | Learned delta dynamics and sampled expectations |

D never builds a tabular dynamics adapter or queries the simulator for counterfactual successors. C disables transition training and warmup. Both neural modes use the bounded scalar-stabilized objective; A uses its existing matrix regularization.

## Training sequence

Use `batch_size_run == batch_size == buffer_size` (default 10). Normal collection replaces the complete main buffer. Each learner call ingests that batch once into the independent CPU transition FIFO.

During the first `transition_warmup_steps` actual training transitions, the runners override actions with independent uniform available-action samples. All steps count toward `t_env`. A batch containing any warmup action trains only the transition model; its actor, critic, and potential updates are skipped. The following complete batch replaces it normally. Warmup can be disabled with zero steps.

Before fitting each new batch, log transition prediction errors. Then train the transition model from its FIFO, freeze its predictions and the current policy, optimize the potential, and finally update the actor/critic using actual-successor shaped rewards. No extra training rollouts are collected. Evaluations, including a new-algorithm-only initial evaluation, use the normal policy and never enter replay.

The parent actor/critic training functions are reused through a local shaped-reward batch view. Existing critic masks and n-step behavior remain unchanged. The new learner uses a temporary private argument copy when presenting per-agent shaped rewards; the shared controller/environment arguments are not modified.

## Networks and defaults

State inputs are the existing raw centralized state vectors. No privileged metadata or new full-state encoding enters any learned network.

| Setting | Default |
|---|---|
| Potential | Shared MLP, state + one-hot agent ID, ReLU layers 128/128 |
| Smooth potential bound | 300; output `B*tanh(raw/B)` |
| Potential final initialization | Small nonzero normal weights, std .001; zero bias |
| Potential Adam learning rate | .0003 |
| Ratio epsilon | .000001 |
| Potential updates / state samples / other-action pairs | 4 (sampled D), 5 (exact C) / 128 / 2 |
| Query chunk target | 4096 rows; a complete focal-action group stays together |
| Transition | State + joint-action one-hots, ReLU layers 256/256, delta output |
| Transition output initialization | Zero delta |
| Transition Adam learning rate | .001 |
| Transition FIFO / minibatch | 100000 / 256 |
| Warmup steps / minibatch updates per warmup batch | 10000 / 50 |
| Main transition interval / minibatch updates | Every learner update / 10 |
| Gradient norm limits | 10 for potential and transition |

These are untuned starting settings. The bound accommodates a previously inspected uniform-policy StageGate reference but not necessarily every GEP solution.

`Potential.forward(states, agent_ids)` produces one potential per query; `all_agents` produces all agent outputs. `DeltaModel.predict_next_state(states, joint_actions, num_samples=1)` returns `[queries, samples, state_dim]`; multiple samples currently repeat a deterministic prediction.

Sampled mode caches rewards, terminal flags and detached successor predictions between
its two moment/gradient passes. Identical state/action/context queries share oracle
and transition predictions; original rows, history-dependent termination, weights and
agent identities are restored before computing moments. The cache is rebuilt every
potential optimizer step, so resampling and parameter updates retain their schedule.
`counterfactual_unique_queries` counts actual oracle/model query rows;
`counterfactual_evaluations` retains the logical two-pass count. Cache memory scales
with the sampled queries and state dimension; network inference remains chunked.

Moment calculations batch groups with the same number of action pairs and available
actions. Each group keeps its own probabilities, weights and agent identity; no
unavailable actions are padded in. Potential forwards and the final agent reduction
keep their original ordering. This reduces Python work and small tensor operations
without changing samples or optimizer steps.

A forced-action GPU regression exposes near-zero gradients where Adam amplifies
batch-shape roundoff: gradient differences below `8e-9` produced about `1e-4`
parameter/shaped-reward drift after four updates. This preserves the mathematical
calculation, but long training trajectories need not coincide. Regression checks
cover this sensitivity explicitly; cross-step caching is not enabled.

For CPU-heavy oracles, set `reward_oracle_workers=4` (default `0`, serial).
A persistent spawn-based pool evaluates unique query rows in chunks of
`reward_oracle_chunk_size` (default 1024). Results retain their original order;
policies, models and sampling remain in the main process. Parallel mode requires
a deterministic, row-independent, picklable CPU oracle. Serial mode also supports
GPU oracles and is usually preferable for cheap vectorized reward functions.
Workers use one Torch thread each and close on completion or failure. Environment
processes wait during learner updates, so ten collection processes plus four oracle
workers do not require fourteen dedicated cores; fewer cores can reduce speedup.

## Environment support and oracle boundary

- **StageGate:** existing reward oracle; public state/action final-stage termination.
- **LBF:** normalized rewards with zero penalties. The private reward context stores the food grid, player positions/levels/hashes, and initial food total. Native loading-set ordering is preserved. Completion is determined separately from accumulated public team reward and counterfactual reward, plus configured limits.
- **RWARE:** standard two-goal layouts, no message bits or inactivity termination. Reward-only calculations reproduce movement/collision rules and analytically average request replacement. Native individual/global/two-stage reward modes and sum/mean scalarization are supported. Termination uses public episode position and configured limits.
- **SMAC/other settings:** not yet supported; require a validated reward and termination adapter.

`GymmaWrapper` captures context only when `env_args.neural_reward_context=True`. Context fields are separate from state and observation fields. The reward oracle returns only scalar rewards; it never exposes its internal movement calculations as transition predictions. It never calls environment `step`/`reset` or consumes environment RNG.

The LBF/RWARE boundary providers preserve existing runner semantics, including limits currently stored as terminal. StageGate collection cutoffs retain successor value. Existing baseline state encodings and reward scaling are unchanged.

Reward-rule source portions mirror lbforaging/rware 2.0.0; the original MIT notice is retained in the adapter module.

## Run commands

```bash
python src/main.py --config=learnmaa2c_neural_gt_stage_gate_mmdp --env-config=stage_gate_mmdp with seed=7
python src/main.py --config=learnmaa2c_neural_gt_stage_gate_mmdp_exact --env-config=stage_gate_mmdp with seed=7
python src/main.py --config=learnmaa2c_neural_gt_lbf --env-config=gymma with env_args.key=lbforaging:Foraging-15x15-3p-5f-v3 env_args.time_limit=50 seed=7
python src/main.py --config=learnmaa2c_neural_gt_rware --env-config=gymma with env_args.key=rware:rware-tiny-4ag-v2 env_args.time_limit=500 seed=7
```

For a short CPU smoke test, use `use_cuda=False use_wandb=False save_model=False t_max=40 batch_size_run=2 batch_size=2 buffer_size=2 test_nepisode=2`, horizon 8, and reduced auxiliary budgets: `transition_warmup_steps=12 transition_warmup_update_steps=1 transition_update_steps=1 potential_update_steps=1 potential_state_batch_size=4`. Exact mode requires zero warmup. Episode-runner smoke tests require all three batch/buffer sizes equal to 1.

For five-seed StageGate comparisons, run each A/C/D configuration with `seed=0,1,2,3,4`, the same agent count/horizon and `t_max=1550000`. D's warmup is included in that budget. These runs are not automatically launched by implementation tests. Compare raw environment returns and wall-clock time, not potential similarity alone.

## Diagnostics and checkpointing

Logs include transition train/online squared error, relative L2 error, zero-delta frequency, FIFO size, warmup state; per-agent signal/noise/ratio; potential gradient norm, range, saturation and drift; oracle, potential, transition and actor/critic timings; physical counterfactual evaluation counts; and CUDA peak allocation when applicable. GPU timings are host-side elapsed times and can include synchronization from CPU oracle calls.

The `neural_gt.th` checkpoint contains both auxiliary networks/optimizers, populated FIFO entries and cursor, update counters, `t_env`, target critic/counters, and Torch CPU/CUDA RNG state. Parent checkpoints contain actor/critic weights and optimizers. Restoring does not restart completed warmup. Changing FIFO capacity on resume is rejected. Environment internal state/RNG is not restored, so resume does not promise bitwise trajectory continuation.

Exact-policy-gradient diagnostics are disabled in neural configurations. The learner requires raw rewards and returns, no previous-action inputs, the shared centralized V critic, and the existing soft policy action selector.

## Recurrent actors (D only)

- Enable memory with `use_rnn=True`; existing configurations still default to false.
- The learner replays each complete episode to recover history-conditioned action probabilities before sampling timesteps. Counterfactual actions keep that history and its action masks fixed.
- A and exact-neural C still require feed-forward policies: their state tables do not represent actor memory.
- Keep EPyMARL's feed-forward `cv_critic` and existing inputs. The potential and transition model also keep their inputs. The accepted approximation is that the actor can remember information missing from the model and critic.
- Previous-action inputs remain disabled. Recurrent runs need recurrent checkpoints; feed-forward checkpoints are not converted. Environment support is unchanged.

```bash
python src/main.py --config=learnmaa2c_neural_gt_rware --env-config=gymma with env_args.key=rware:rware-tiny-4ag-v2 env_args.time_limit=500 use_rnn=True seed=7
```

## Core-file review

| File | Opt-in change |
|---|---|
| `src/run.py` | Adds neural batch fields/metadata; optional initial evaluation; reads restored learner step count when available |
| `src/runners/episode_runner.py` | Records optional reward context and overrides training actions during neural warmup |
| `src/runners/parallel_runner.py` | Same behavior with per-actual-transition warmup counting; ignores final observation-only action slots |
| `src/envs/gymma.py` | Optional context metadata/capture; existing state, observation, reward, step, and reset methods retain their semantics |
| Learner registry | Registers the separate learner |

The episode buffer implementation, existing learners, action selectors, and original configurations are not edited. Existing baseline runs do not enable the new schema fields, context capture, warmup, or initial evaluation flag.

### Baseline parity verification

Short CPU runs compared the pre-change Git HEAD against the modified working tree with seed 7, horizon 8, batch/collection/buffer size 2, and `t_max=30`. All saved model and optimizer checkpoint tensors were bitwise identical for MAA2C, MAPPO, COMA, DrReinforceR, and DrMAPPO on both `Foraging-15x15-3p-5f-v3` and `rware-tiny-2ag-v2` (10 paired comparisons). This establishes short-run parity for those configurations; full paper runs and SMAC were not repeated.

### Independent potentials (experimental)

Set `potential_architecture=independent` for C or D. The default `shared`
retains the original network, initialization and global gradient clipping.
Independent mode uses a state-only MLP per agent (same widths, ReLUs,
`bound*tanh(raw/bound)` and small nonzero final weights). Queries are grouped
by agent and count bucket for batched evaluation, with less than 2x query
padding and no per-query weight copies. Parameters and Adam moments are disjoint.
Each agent's full gradient is clipped separately at 10.

The mean-of-ratios objective, including its 1/N factor and denominator epsilon,
is unchanged. Reward/model queries, masks, occupancy, caches and actor/critic
training are unchanged. Old checkpoints without architecture metadata load as
shared; architecture mismatches fail before loading learner weights.

For the initial StageGate D comparison use 10 agents, seed 1515895235,
horizon 50, 1.5M steps, **one potential update**, and the existing tuned settings.
Do not change C's YAML default of five updates. Compare per-agent signals,
noises, ratios, `potential_grad_norm_agent_*` and
`potential_clipped_grad_norm_agent_*` (independent only, last update),
`shaping_reward_rms_agent_*`, task return and runtime. Existing running jobs
will not acquire the new diagnostics. Improvement supports a role for
sharing/clipping, but independent networks also increase capacity. Output-scale
regularization is a separate experiment. Same seed does not mean identical RNG
trajectories across different architectures.

CPU microbenchmark (one thread, float32, 2,048 queries, state dimension 110,
width 128, median of five after three warmups; other jobs remained running):

| Agents | Shared forward/backward/clip+Adam ms | Independent ms | Parameters shared/independent MiB | Adam state MiB |
|---|---|---|---|---|
| 4 | 1.79 / 3.08 / 0.63 | 2.87 / 2.70 / 0.88 | 0.120 / 0.471 | 0.239 / 0.941 |
| 10 | 1.67 / 2.81 / 0.58 | 2.81 / 3.46 / 1.25 | 0.123 / 1.177 | 0.245 / 2.354 |
| 20 | 1.88 / 2.46 / 0.61 | 4.11 / 4.36 / 2.42 | 0.127 / 2.354 | 0.255 / 4.707 |

Balanced workloads above cost about 1.2–2.2x in total; skewing 75% of queries
to one agent gave about 1.5–2.5x. These are network-only CPU timings, not
end-to-end or GPU training estimates. Memory excludes gradients and activations.
