# LearnMAA2C-GT

LearnMAA2C-GT computes an exact discounted occupancy from a known tabular model,
solves one learnability GEP per agent before each training update, and trains
MAA2C with `r_i = r_team + gamma * E[Phi_i(next_state) | state, joint_action] - Phi_i(state)`.
The expectation is exact under the supplied model. Training indexes the cached
table `L @ Phi_nt.T`, where `L = gamma * P - E` and the terminal column is
omitted because its potential is zero. The base team reward remains the raw
observed replay reward.
The shared critic still receives agent identity and learns per-agent values.
The [detailed specification](LEARNMAA2C_GT_SPEC.md) contains the equations and
implementation traceability.

## Run StageGate

Use the repository's normal dependency installation (`requirements.txt` and
`env_requirements.txt`). NumPy, SciPy, and PyTorch are required; no new package
is introduced. From the repository root:

```bash
python src/main.py --config=learnmaa2c_gt_stage_gate_mmdp --env-config=stage_gate_mmdp with seed=7
```

For a short CPU run without W&B or model saving:

```bash
python src/main.py --config=learnmaa2c_gt_stage_gate_mmdp --env-config=stage_gate_mmdp with \
  env_args.n_agents=3 env_args.time_limit=8 use_cuda=False use_wandb=False \
  save_model=False t_max=64 batch_size_run=2 batch_size=2 buffer_size=2 test_nepisode=2
```

The normal StageGate model has 16 agents, 17 states, and just 256 effective
state-action rows. Small models can also use exact full enumeration:

```bash
python src/main.py --config=learnmaa2c_gt_stage_gate_mmdp --env-config=stage_gate_mmdp with \
  env_args.n_agents=3 dynamics_adapter=full_enumeration dynamics_model=stage_gate_mmdp
```

Three-agent StageGate uses 81 full rows versus 9 reduced rows. Both represent
the same analytical problem. Full enumeration is unsuitable for 16 agents.

## Micro-LBF with strict one-step alignment and free ties

Select `gep_alignment=strict_with_tie_breaking` on the existing learner. The
default `none` selects the original GEP. For each agent, state and fixed
teammate action, orient each strictly ordered pair toward the higher immediate
team reward. Require its shaped gap to be at least `gep_alignment_margin`
(default `1e-4`). Equal team rewards can acquire either order or remain tied.
All comparisons come from the reachable model, including states absent
from replay. Under sum scalarisation, the 210 nonterminal states and 7,560
joint-action rows give 60 strictly ordered pairs per agent.

The solver first checks the normalized leading GEP table. A failing agent
gets a full-table SLSQP solve for the same regularized quotient, with an
analytic gradient, objective tolerance `1e-10` and up to 300 iterations per
start. It checks both the affine inequalities in float64 and the differences
of individually rounded shaped rewards against the margin minus
`gep_feasibility_tol` (default `1e-7`). The learner repeats the latter check
on its training device.

The global upper bound starts at the unrestricted leading eigenvalue plus a
roundoff allowance. When a simple leading direction violates an inequality,
a finite constrained maximizer must lie on a boundary. The GEP on each
boundary plane and on the plane at infinity bounds those cases. Above the
second eigenvalue the homogeneous superlevel set splits into two convex cones.
For each cone, the solver also tries a nonnegative combination of the
inequalities that separates the leading direction from the feasible set.
The GEP on that separating plane bounds the feasible portion of the cone.
Taking the larger of the two cone bounds accounts for both signs of the
leading direction. `certified` means the upper bound exceeds the feasible
regularized quotient by at most `1e-6 * max(1, abs(upper_bound))` within
floating-point arithmetic. Every uncertified candidate carries its own bound
and remaining gap. The raw learnability ratio is logged separately.

### Seed 7 CPU smoke and time-index audit

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python src/main.py \
  --config=learnmaa2c_gt_micro_lbf --env-config=gymma with \
  env_args.key=lbforaging:Foraging-micro-4x4-2p-1f-coop-v3 env_args.time_limit=50 \
  seed=7 use_cuda=False t_max=1000 test_nepisode=10 learner_log_interval=1 \
  log_interval=1 save_model=False pg_diagnostics_enabled=False gep_print_first_update=True \
  gep_alignment=strict_with_tie_breaking
```

Use the same command with `gep_alignment=none` for the baseline. The runner
checks its budget between whole rollout batches and continues at equality.
The aligned run fitted three times through 1,500 steps. The baseline fitted
three times through 1,490 steps. Both recorded mean evaluation team return
0.1 in ten episodes at step 500. This single early evaluation leaves the
relative learning performance open.

| Step | Agent | Raw quotient | Regularized quotient | Global upper bound | Bound gap | Alignment + certificate (CPU s elapsed) |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0 | 50.55927 | 48.8290731 | 48.8290786 | 5.45e-6 | 0.266 |
| 500 | 1 | 81.38703 | 78.9692637 | 78.9692713 | 7.64e-6 | 0.253 |
| 1000 | 0 | 53.12447 | 51.0955628 | 51.0955690 | 6.19e-6 | 0.315 |
| 1000 | 1 | 86.43273 | 83.5951562 | 83.5951649 | 8.71e-6 | 0.310 |
| 1500 | 0 | 56.93819 | 54.4059063 | 54.4059136 | 7.32e-6 | 0.334 |
| 1500 | 1 | 94.06858 | 90.5167479 | 90.5167583 | 1.04e-5 | 0.327 |

All six agent fits required constrained optimization and met the global
tolerance. The minimum training-dtype gap was `9.9999830127e-5` at each
fit. The two-agent solve, including shared occupancy, matrices and the
original GEP, took 1.025, 1.127 and 1.171 seconds. A controlled one-state
test exercises direct acceptance and a constrained optimum with an analytical
solution. A separate fixture verifies the uncertified status.

`run_sequential` collects complete episodes before sampling replay.
`LearnMAA2CGTLearner.train` calls `_update_potentials` once, then
`_shaped_rewards` supplies the entire reward tensor to
`train_critic_sequential`. Adjacent real transitions use the same fit for both
terms at the shared state. A refit occurs between learner calls. Replaying
an episode after a refit reshapes its entire sampled sequence. The numerical
audit replayed actual simulator paths under each of two fitted tables.
The largest absolute residual against
`-Phi(s_0) + gamma**T * Phi(s_T)` was `3.55e-9` at collection (zero terminal
potential) and `9.26e-9` at the 50-step timeout (observed successor potential).
The maximum difference between the consumed collect-versus-fail gap and
`1 - gamma * Phi(fail_successor)` was `4.37e-7`. The audit used the reward
tensor before critic bootstrapping. The inherited critic boundary behavior
is described below.

## Supported environments and assumptions

| Environment | Support |
|---|---|
| `gymma` / `StageGateMMDP-v0` | Included; structured or small full-enumeration model |
| Micro-LBF (`Foraging-micro-4x4-2p-1f-coop-v3`) | Included; exact Micro-LBF adapter and reward oracle |
| Other finite tabular MMDPs | Add a model adapter and matching reward oracle |
| `NStepMatrixGame-v0`, SMAC, other environments | No included dynamics adapter |

The method requires known stationary transitions, exactly one terminal state,
and a known initial distribution. Agent policies must be independent conditional
on state; observations and available actions must be determined by that state.
An agent marked inactive must affect neither reward nor transitions at that state.

The learner enforces `use_rnn=False`, `obs_last_action=False`, `basic_mac`,
the existing `rnn` agent in MLP mode, masked `pi_logits`, `soft_policies`,
`cv_critic`, `common_reward=True`, and `add_value_last_step=True`.
Both `sum` and `mean` team-reward scalarisation work when the oracle matches.

**Rewards stay raw.** `standardise_rewards=True` is rejected: subtracting a
reward mean can change preferences when episode length depends on actions.
`standardise_returns` is a separate critic option, disabled by default.

A true terminal has zero potential. A time-limit truncation retains its
successor potential: occupancy describes the underlying discounted MDP, with
the time limit treated as a collection cutoff. StageGate returns its internal
`truncated` flag as `info["episode_limit"]` for the vanilla EPyMARL runners.
Goal termination wins even when the goal is reached exactly at the time limit.

## Fair comparison and inherited limitations

The StageGate configs `maa2c_stage_gate_mmdp`, `drmaa2c_gt_stage_gate_mmdp`, and
`learnmaa2c_gt_stage_gate_mmdp` all use feedforward actors (`use_rnn=False`),
raw rewards (`standardise_rewards=False`), no return standardization, and
`add_value_last_step=True`. Their optimizer settings, batch sizes, critic
architecture, entropy coefficient, and n-step horizon match.

Learn inherits `ActorCriticLearner.train_critic_sequential` and `nstep_returns`
without an override, and uses DR's exact training mask and actor-loss policy
handling. The shared runners retain their behavior from before Learn was added.
The analytical policy query still masks and renormalizes available actions.

This deliberately retains vanilla boundary errors for baseline parity:

- At the global batch end, the return helper bootstraps even from a true
  terminal state; the critic does not enforce a zero terminal prediction.
- A truncation before the global batch end can lose or misweight its successor
  bootstrap. The legacy mask can also count its final observation as a training
  row. PBRS lookup requires a filled successor and zero-fills such fictitious
  rows, but does not correct the shared training mask.
- A pure truncation at the global batch end does retain its value bootstrap.
  Standard StageGate time-limit truncations all occur at that common horizon.

For deterministic dynamics, these rewards equal sampled-transition PBRS and
telescope on each actual trajectory. For stochastic dynamics, the corresponding
identity holds in expectation. The shaping term is not masked by the sampled
termination flag: terminal probability is already represented by the model's
omitted terminal column, and transient transition rows are not renormalized.
The remaining truncation potential cancels in expectation with a consistent shaped bootstrap
`V_shaped = V_true - Phi`; exact cancellation is not guaranteed where the
inherited return helper mishandles a boundary. The algorithm comparison accepts
these limitations rather than giving Learn a different critic implementation.

## Settings and diagnostics

| Setting | Default | Purpose |
|---|---:|---|
| `gamma` | `0.99` | Must satisfy `0 <= gamma < 1` |
| `gep_eps` | `1e-6` | Positive diagonal regularization of each denominator |
| `gep_scale_tol` | `1e-8` | Minimum absolute trailing eigenvector component |
| `gep_signal_tol` | `1e-10` | Nonnegative absolute signal floor; zero disables only this floor |
| `gep_print_first_update` | `False` | Print the full applied potential table and per-agent solve diagnostics once |
| `tabular_max_rows` | `4096` | Refuse oversized enumeration before allocation |

Solves run on CPU in float64; actors and critics can run on CPU or CUDA.
The existing training/checkpoint commands apply. Potentials are recomputed
from the current actor after loading; evaluation needs only the actor.

A visible `LearnMAA2C-GT WARNING` means that agent uses zero potential for
that update because its signal is unresolved or its solve or scaling failed. Check `gep_fallback_agents`,
`gep_fallback_count`, `potential_abs_max`, and `shaped_reward_mean`.
Large valid potentials are not clipped; degenerate GEPs need not have unique
potentials. This implementation does not establish improved learning performance.

### Zero-signal guard

For each agent, assemble a reference using the same signal-block weights but
replace every covariance subtraction `diag(p) - p p^T` with `diag(p) + p p^T`.
Contract those blocks with elementwise absolute `L_tilde` and sum their diagonal
entries to obtain `S_i`. This reference uses uncancelled terms, so a matrix made
entirely of cancellation noise is not compared only against its own tiny norm.

```text
D = max(1, K_eff, |S_nt| + 1)
threshold_i = max(gep_signal_tol, 64 * float64_machine_epsilon * D * S_i)
```

If `trace(A_i) <= threshold_i`, skip the eigensolve and use zero potential.
Otherwise solve the original regularized GEP and check `u^T A_i u > threshold_i`
for its selected eigenvector normalized to Euclidean norm one. A failed check
also uses zero potential, with reason `unresolved_direction_signal`. This stops
tiny nullspace noise from winning merely because its denominator is tiny. It
does not select a substitute eigenvector. Existing finite-value and affine
scaling checks still apply.

The relative term is a conservative roundoff estimate, not a formal error bound.
The absolute floor intentionally rejects sufficiently small real signals, so
the guard is not completely invariant to reward or occupancy scale. Adjust the
floor explicitly for unusually small units. No `lambda_max` threshold, potential
clipping, or shift normalization is added. Even above the guard, repeated top
eigenvalues can make potentials nonunique.

### First-update printout

Enable `gep_print_first_update=True` on the command line. The first nonempty
training call prints before optimization, once per learner instance (including
after a restart). Printing does not change training or checkpoints.

The output includes the complete `Phi` table with state columns and terminal
ID, plus per-agent `trace_A`, `trace_B`, reference scale, effective threshold,
raw `lambda_max`, raw `x_last`, selected-direction signal, relative GEP residual,
status/reason, and maximum absolute potential. A skipped solve has unavailable
eigenpair statistics.

Unshaped quotients use `[0, ..., 0, 1]`; applied-shaped quotients use
`[Phi_nt, 1]`, including any zero-potential fallback. Both unregularized (`B`)
and regularized (`B + gep_eps I`) quotients are printed. Only an accepted
shaped **regularized** quotient should match `lambda_max` within numerical
conditioning. Large matrix scales relative to fixed `gep_eps` can make this
comparison inaccurate even with a small residual. `nan` denotes an
unavailable value or undefined `0/0`; `inf` denotes nonzero signal divided by
exactly zero noise. No epsilon is silently added to unregularized quotients.

## Add a tabular environment

Subclass `TabularDynamicsAdapter` and register its factory in the dynamics
registry. Supply state/terminal IDs, `rho_0`, active agents, full-state policy
input tables, exact transition probabilities, and a replay-state decoder.
The base class builds transient operators and queries the unchanged oracle once.
Its vectorized `state_actions_to_row_indices(states, actions)` accepts integer
full-state IDs of shape `[...]` and joint actions of shape `[..., n_agents]`,
returning long row indices on the states' device. Inputs may be tensors or arrays;
the result is a tensor. Lookup uses cached per-device offsets and mixed-radix
action weights in the adapter's active-agent order. Inactive actions do not
affect the row; terminal states and out-of-range indices are rejected. Use
`states_to_indices` first to decode replay observations into full-state IDs.
For full enumeration, select `dynamics_adapter=full_enumeration` and set
`dynamics_model` to your registered model. Padded action slots must have defined
model/oracle queries and zero availability. See the base-class docstrings and
[reward-oracle guide](DRMAA2C_GT_ENV_GUIDE.md) for the contracts.

Run the focused verification with:

```bash
python -m pytest -q tests/test_learnmaa2c_gt.py
```
