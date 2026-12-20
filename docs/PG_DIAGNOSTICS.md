# Tabular policy-gradient diagnostics

MAA2C, DRMAA2C-GT, and LearnMAA2C-GT can measure policy-gradient MSE, empirical
bias norm, and variance against the exact **original-task** gradient at each
algorithm's own current policy. This feature logs scalars alongside the normal
training metrics; it never changes the training estimator or optimizer.

## Configuration

```yaml
pg_diagnostics_enabled: True
pg_diagnostics_batches: 16        # M, must be an integer >= 2
pg_diagnostics_interval: 100000   # training environment steps
pg_diagnostics_initial: True     # before the first actor update
pg_diagnostics_reference_norm_min: 1.0e-8 # minimum norm for relative errors
```

The StageGate environment config supplies its dynamics adapter, reward oracle,
and explicit `pg_diagnostics_objective: discounted` declaration, enabling all
three StageGate baselines. Environments without the required contract are
skipped with a once-per-run explanation. Disable the feature for timing runs.

For a short CPU run (replace the algorithm with `maa2c_stage_gate_mmdp` or
`drmaa2c_gt_stage_gate_mmdp` to inspect those estimators):

```bash
python src/main.py --config=learnmaa2c_gt_stage_gate_mmdp --env-config=stage_gate_mmdp with \
  env_args.n_agents=3 env_args.time_limit=8 use_cuda=False use_wandb=False \
  save_model=False t_max=32 batch_size_run=2 batch_size=2 buffer_size=2 \
  test_nepisode=2 pg_diagnostics_batches=2 pg_diagnostics_interval=16 seed=7
```

The initial checkpoint uses the actual `t_env` at the first actor update,
usually after collecting the first training batch. Later checkpoints use the
first update crossing each interval, without repeatedly processing missed
intervals. Restarting creates a new diagnostic schedule; the initial-checkpoint
option also applies after loading a model. Diagnostics do not run in evaluation.

## Reference objective and estimator versions

The reference is the ascent gradient of raw team return

$$J(\theta)=\mathbb E_{\rho_0,\pi_\theta}\left[\sum_t\gamma^t R_t\right].$$

`R` uses the configured environment `sum`/`mean` reward scalarization. There is
no hidden agent average, episode-length normalization, or parameter-count
normalization in the reference. Exact per-agent contributions differentiate
that agent's NN scores over the **same shared parameter coordinates**; their
sum is the shared-network gradient.

For `objective: discounted`, solve the transient Bellman equation for exact
original-task V/Q/advantages. Existing occupancy is `(1-gamma)` times discounted
visitation; divide by `(1-gamma)` for this objective and do not renormalize
transient mass. This objective requires `gamma < 1`. StageGate's time limit is
a collection cutoff, not task failure, as declared in its adapter and config.

Diagnostics support discounted tasks without a fixed task horizon. Episodes
may end at genuine terminal states or at a collection cutoff/episode limit.
By default the final observation at a collection cutoff supplies a bootstrap
value. The diagnostic sampler follows training's `truncation_as_termination`
setting and the sampled advantages share training's n-step targets and reward
transforms. The exact reference always evaluates the full discounted task,
independently of the collection limit. Treating cutoffs as terminal can
therefore introduce bias relative to that reference.

Occupancies, advantages, and expectation weights are detached during the exact
NN score-function calculation. The two sampled estimates use the same frozen
advantages.

- **actual:** exactly the entropy-free training actor surrogate, expressed as
  ascent. It divides by `n_agents * number_of_valid_transitions`, has no outer
  `gamma**t`, and retains training's `log(pi_taken + 1e-10)` stabilization.
- **objective_aligned:** uses those same advantages and stabilized NN scores,
  but multiplies by `gamma**t` and divides by the fixed number of episodes `B`.
  It has no extra division by the number of agents or sampled timesteps.

The exact reference uses true policy scores. Diagnostic probability tables are
renormalized in float64 after float32 NN evaluation; training's original policy
calculation is preserved in both sampled surrogates. Score stabilization can
therefore introduce a small additional estimator bias near zero probabilities.

`actual` bias includes its weighting and normalization mismatch against J.
Aligned diagnostics remove those outer differences but can still have bias due
to critic error, reward/return normalization, finite collection, and the
inherited estimator. Frozen normalized advantages are not secretly converted
to different reward units. In particular, a collection cutoff does not make a
finite trajectory contain all the scores needed for an infinite task's gradient.

## Snapshot and isolation

For the sampled-estimator diagnostics, capture at the shared critic calculation after targets and TD errors have
been computed, **before** the critic optimizer changes its parameters. The
current actor uses the cached predictions from this point, although the critic
optimizer step finishes before actor backward. Capture the actor, current and
target critics, potentials/reward oracle, and normalization statistics.

Return standardization uses two frozen transforms: the old statistics used to
denormalize bootstrap predictions, and the updated statistics used to normalize
targets. Reward statistics have already been updated by the normal training
batch. Every diagnostic batch reuses those same transforms without updating
them. LearnMAA2C's potential function has already been solved for the current actor and is
held fixed over all diagnostic batches; no per-batch GEP is solved.

Sample M independent fresh on-policy model batches, each with `args.batch_size`
episodes, using private checkpoint/batch RNG streams. These batches match
the training horizon, observations, scalar rewards, action availability,
termination flags, filled final observations and padding. Unused final action
slots are zero; supported policies/critics cannot consume last-action history.
No training replay or training environment is sampled, reset, or advanced.
Model batches do not model an old-policy replay-buffer mixture.

NN gradients are computed on independent copies using `autograd.grad`.
Training `.grad` fields, optimizers, hidden states, module modes, statistics,
potential counters and interaction counts are untouched. Python, NumPy, Torch
CPU and initialized CUDA RNG streams are restored even on diagnostic failure.
Runtime is extra wall time, not extra training environment steps.

## Logged quantities

For both versions, the primary metric namespace is
`pg_diagnostics/{version}/shared/{mse,bias_norm,variance}`.
Only shared-network summaries are logged. They sum agent contributions before
computing errors and include cross-agent covariance. Individual per-agent and
concatenated metrics are not logged.

For M gradient vectors and their mean:

```text
mse       = sum(||g_m - g_star||^2) / M
bias_norm = ||mean_g - g_star||
variance  = sum(||g_m - mean_g||^2) / (M - 1)
```

Streaming accumulation uses float64. The identity
`mse = bias_norm**2 + (M-1)/M * variance` provides a consistency check.
`bias_norm` is empirical and retains Monte Carlo uncertainty; it is not an
unbiased estimate of population bias. No full gradient vectors are logged.

Every estimator version and gradient group also logs `normalized_mse`,
`normalized_bias_norm`, and `normalized_variance`, using the shared reference
norm logged once as `pg_diagnostics/reference_gradient_norm`:

```text
normalized_mse       = mse / reference_gradient_norm**2
normalized_bias_norm = bias_norm / reference_gradient_norm
normalized_variance  = variance / reference_gradient_norm**2
```

Raw metrics remain unchanged. `normalized_valid` is 1 when the reference norm
is finite and at least `pg_diagnostics_reference_norm_min` (default `1e-8`, a
configurable finite positive threshold). Otherwise it is 0 and normalized
ratios are omitted at that checkpoint; the denominator is never clamped.
Check this flag when plotting sparse histories, since plotting tools may connect
valid points across omitted checkpoints. The threshold applies separately to
each logged group.

Normalized metrics express error relative to the original-task gradient's
magnitude. They do not remove the `actual` estimator's weighting/normalization
mismatch or make comparisons between different current policies controlled
experiments. Prefer `objective_aligned/shared` for relative estimator error.

Direction and magnitude are logged for both estimator versions under the same
`pg_diagnostics/{version}/shared/` prefix:

| Metric | Definition |
| --- | --- |
| `mean_gradient_cosine_similarity` | `cos(mean_g, g_star)` |
| `mean_gradient_norm_ratio` | `norm(mean_g) / norm(g_star)` |
| `mean_gradient_dot_product` | `dot(mean_g, g_star)` |
| `normalized_mean_gradient_dot_product` | `dot(mean_g, g_star) / norm(g_star)**2` |

Cosine +1 means aligned ascent directions, 0 means orthogonal, and -1 means
opposite directions. A norm ratio of 1 means equal magnitude. These metrics
describe the estimated mean update, computed by averaging the M gradient
vectors first. Use them together with variance to investigate whether the
estimator supplies a useful systematic direction. Individual batch cosines
and norm ratios are not logged.

The raw dot product is always logged, including when the reference norm is zero
or below threshold. The cosine, norm ratio, and normalized dot product are
omitted when `normalized_valid=0`, using the same reference norm threshold as
the relative errors. A zero mean gradient has magnitude
ratio zero but no defined cosine. `mean_gradient_cosine_valid` is 1 when the
mean cosine is defined, otherwise 0 and the mean cosine is omitted. The mean
gradient is not thresholded at `1e-8`: even small nonzero mean gradients retain
a direction, which should be interpreted alongside their norm ratio. Cosines
are clipped to [-1, 1] only to correct floating-point roundoff.

The raw dot product measures the first-order original-task improvement signal
for an ascent step along the mean gradient: for a small step size alpha,
`J(theta + alpha * mean_g) - J(theta)` is approximately
`alpha * mean_gradient_dot_product`. It is signed and is not a projection norm.

The normalized dot product is `r*c`, where r is the mean-gradient norm ratio and
c is the mean-gradient cosine. Positive values indicate a positive component
along the exact ascent direction, negative values an opposing component, and 1
matches the reference projection (possibly with additional perpendicular
components). Both dot products are calculated directly from the vectors. A
zero mean gives dot product zero even though its cosine is undefined. Neither
dot product is clipped. These describe the raw estimator, before clipping or
Adam, rather than actual optimizer progress.

The normalized field replaces the former `mean_gradient_projection_ratio`;
its numerical definition is unchanged. For future metrics, preserve this
raw/normalized convention: retain the raw quantity, prefix its normalized
counterpart with `normalized_`, document the denominator, and omit only the
normalized quantity when the reference norm fails the configured threshold.

Additional scalar keys are `reference_gradient_norm` and `runtime_seconds`.
The shared reference norm is not repeated inside estimator namespaces, and
`reference_return` is not logged. `runtime_seconds` measures
diagnostic computation overhead at each checkpoint. The number of diagnostic
batches, episodes per batch, and collection limit remain configured through
`pg_diagnostics_batches`, `batch_size`, and the environment episode limit; they
are not logged as diagnostic scalar metrics.
All are under `pg_diagnostics/` and logged against training `t_env` through
the existing logger/W&B buffer, including its normal final flush.

## Actual optimizer-step effects

At the same supported diagnostic checkpoints, measure the real actor step for
MAA2C, DRMAA2C-GT, and LearnMAA2C-GT. Immediately before `optimizer.step()`,
after the critic update, actor backward and gradient clipping, copy the actor's
parameters and compute exact original-task return `J_before` and shared ascent
gradient `g`. Immediately after that single real step, measure
`u = theta_after - theta_before` and exact original-task return `J_after`.
This captures Adam's actual state and learning rate, entropy and clipping;
no simulated step or extra optimizer call is used. The reference objective is
the same discounted original task as the existing PG diagnostics.

Log once per checkpoint under `pg_diagnostics/optimizer_step/shared/`:

| Metric | Definition |
| --- | --- |
| `update_norm` | `norm(u)` |
| `predicted_gain` | `dot(g, u)` |
| `actual_gain` | `J_after - J_before` |
| `nonlinear_residual` | `actual_gain - predicted_gain` |
| `update_alignment` | `dot(g, u) / (norm(g) * norm(u))` |

`predicted_gain` is the first-order prediction; `actual_gain` directly measures
whether the optimizer improved the task objective. The residual records their
difference, including curvature and finite-step effects. These measure the real
training update, not the mean of the M sampled diagnostic gradients. There is
one set of optimizer-step metrics, rather than separate estimator versions.

Maintain raw/normalized pairs: `normalized_update_norm = update_norm / norm(g)`;
`normalized_predicted_gain`, `normalized_actual_gain`, and
`normalized_nonlinear_residual` divide their corresponding raw values by
`norm(g)**2`. The cosine is already dimensionless. The step namespace's
`normalized_valid` is 1 when the reference norm meets
`pg_diagnostics_reference_norm_min`, otherwise 0 and only normalized values are
omitted. `update_alignment_valid` is 1 only when both reference and update norms
meet that same threshold; otherwise alignment is omitted. Raw values remain,
including zero updates, and denominators are never clamped. The default
threshold is `1e-8`. Before/after return values are used internally and are not
logged as additional metrics.

Exact evaluations use copied actors and preserve training RNG state, gradients,
hidden state, module modes and statistics. No training environment is stepped.
`runtime_seconds` includes both estimator and optimizer-step diagnostic work,
excluding the real actor update's execution time. Disabled, unsupported and
non-checkpoint updates do not run this measurement.

## Training gradient-norm variability

`agent_grad_norm_std` measures the standard deviation of actual training
actor-gradient L2 norms over the most recent `agent_grad_norm_std_window`
updates (default 100, configurable integer >= 2). It runs for MAA2C,
DRMAA2C-GT, and LearnMAA2C-GT even when model-based PG diagnostics are disabled
or unsupported, and requires no extra rollouts or backward passes.

Each successful actor update contributes the full actor-loss gradient norm,
including entropy and the algorithm's existing aggregation factors, before
gradient clipping and Adam. It reuses the pre-clipping norm returned by
`clip_grad_norm_`, the same quantity logged as `agent_grad_norm`. Gradients
are measured over the shared actor's parameters, excluding the critic loss.

For the N available norms in the rolling window:

```text
agent_grad_norm_std = sqrt(sum((norm_k - mean_norm)**2) / (N - 1))
```

All actor updates are recorded, including those between logging events. The
metric is logged at `learner_log_interval` against training environment steps,
once at least two updates have been observed. During warm-up it uses the
available updates, up to the configured window size. Its history restarts when
a learner is created or a model is loaded in a fresh process. Values use raw
gradient units; no `0.01` scaling or reference-gradient normalization is applied.

This tracks magnitude variability along changing training policies; it is not
the frozen-policy gradient-vector variance in `pg_diagnostics`. Gradients with
identical norms can point in opposite directions and give zero norm standard
deviation. The statistic also includes changes due to learning, not just batch
sampling noise. Standard errors across random seeds require separate runs.

## Supporting another tabular environment

Register its existing dynamics adapter and reward oracle and implement
`get_diagnostic_spec()` on the adapter. Return `None` to declare unavailable
sampling semantics. A discounted task's example contract is:

```python
return {
    "objective": "discounted",
    "collection_horizon": 50,  # must equal the training environment limit
    "reward_mode": "deterministic",  # reward is exactly R(s,a)
    "boundary": "terminal_or_limit",
}
```

The contract certifies that the state/observation/action-mask tables, initial
distribution, stationary transitions, reward scalarization, and goal/limit
semantics reproduce training. Validate this contract against the environment,
as the StageGate tests do. Runtime checks compare encountered replay inputs and
the configured collection horizon against the adapter.

For stochastic rewards declare `reward_mode: stochastic` and implement:

```python
def sample_rewards(self, states, joint_actions, next_states, rng, reward_oracle):
    # Return one scalar team reward per row, using only the supplied private rng.
    ...
```

This must reproduce the conditional reward distribution given `(s,a,s')`;
its expectation under the supplied transitions must match the reward oracle.
Missing samplers skip diagnostics with an explanation rather than replacing
random rewards by their expectation. Full-enumeration adapters delegate these
hooks to their underlying model. Inactive actions must be irrelevant to the
modeled reward and transition distributions, not just their means.

Policies must be exactly evaluable from the model's finite state tables:
currently BasicMAC with `pi_logits`, `soft_policies`, no recurrent history or
last-action inputs, no dropout/batch-dependent actor layers, and common scalar
rewards with a `cv_critic` or `cv_critic_ns` value critic. Finite models needing history must expose an adequate state-based
representation before being supported. Existing enumeration limits still apply.

Run `python -m pytest -q tests/test_pg_diagnostics.py`. Its exact-return
autodifferentiation validation is outside the training loop.
