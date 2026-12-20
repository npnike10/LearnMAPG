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

A true terminal has zero potential. A collection cutoff retains the successor
potential. StageGate reports a goal as terminal even when it occurs exactly
at the limit. Reaching the limit alone truncates the episode.

## Critic targets and fair comparisons

Learn, DR and vanilla MAA2C share the [episode boundary rules](EPISODE_BOUNDARIES.md)
and n-step critic targets. An action needs both its current and successor
observations. The final observation can supply a value estimate at a cutoff.
It never counts as an extra action for reward lookup or training.

For deterministic dynamics the shaping terms telescope along each trajectory.
For stochastic dynamics the identity holds in expectation. The model already
assigns zero potential to terminal successors. Masking the expectation by the
sampled ending or renormalizing the transient probabilities would change it.
At a cutoff, the remaining potential cancels with a consistent shaped value
estimate `V_shaped = V_true - Phi`. This assumes the default bootstrap settings
and an accurate critic.

The StageGate presets for these three methods use feedforward actors,
batches of 10, raw rewards and unstandardized returns. Their learning rates,
hidden dimensions, entropy coefficients and target update schedules vary.
Vanilla uses `q_nstep=10` and DR and Learn use `q_nstep=5`. For a reward-only
comparison, match the effective learner settings to the tuned vanilla baseline
and evaluate on the original team reward.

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
