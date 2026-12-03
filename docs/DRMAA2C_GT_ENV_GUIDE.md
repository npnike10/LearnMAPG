# Adding an Environment for DRMAA2C-GT

`drmaa2c_gt` computes per-agent difference rewards from the environment's
ground-truth reward function. To support a new environment, provide a pure
reward oracle that can evaluate the environment reward from a stored state and
a joint action, including every detail that affects reward (for example,
timestep-dependent sign changes, terminal conditions, and reward
scalarisation).

## Oracle contract

Implement an oracle class with:

```python
class MyEnvRewardOracle:
    def __init__(self, args):
        ...

    def evaluate(self, states, joint_actions):
        ...
```

`evaluate` receives flattened tensors:

- `states`: shape `[K, state_dim]`
- `joint_actions`: shape `[K, n_agents]`, containing integer action indices

It must return one scalar ground-truth reward per row, shape `[K]`. The method
must be deterministic, side-effect-free, and must not depend on a live
environment instance. DRMAA2C-GT calls it for the actual joint action and for
all focal-agent counterfactual actions in a training batch.

The stored environment state must contain enough information to reconstruct
the reward. If reward depends on information not present in `state`, expose
that information in the replay batch and update the DRMAA2C-GT learner's
oracle call accordingly. Do not silently approximate the missing state.

### Terminal and padded replay rows

DRMAA2C-GT evaluates counterfactual rewards over complete replay tensors
before applying its training mask. Consequently, an oracle can receive valid
pre-transition states alongside terminal successor states and zero-padded
rows. Its `evaluate` method must safely handle all three:

- return the exact environment reward for valid pre-transition rows;
- return zero for terminal or padded rows; and
- never use a terminal sentinel as an index into an action or agent dimension.

For example, if an environment encodes terminal state as stage `N`, but joint
actions contain only agent columns `0` through `N - 1`, clamp or otherwise
guard the index used for tensor access and explicitly mask terminal rows out
of the reward condition. This keeps batched CUDA gathers safe while preserving
the reward definition on valid rows.

Before registering a new oracle, verify it on valid, terminal, and padded
inputs, and compare valid-row outputs directly against the environment reward.

## Registration

1. Add the oracle implementation under `src/utils/reward_oracles/`.
2. Register it in `src/utils/reward_oracles/__init__.py`:

   ```python
   from .my_env import MyEnvRewardOracle

   REGISTRY["my_env"] = MyEnvRewardOracle
   ```

3. Set the algorithm configuration's `ground_truth_reward_oracle` to the
   registry key and use the `drmaa2c_gt_learner` learner.

The oracle must match the environment's reward convention exactly. In
particular, if the environment aggregates per-agent rewards using `sum` or
`mean`, the oracle must return the same scalar convention. A mismatch between
the environment and oracle gives DRMAA2C-GT incorrect policy-gradient
directions even when the environment itself is correct.

The n-step matrix-game implementation is one example:
`src/utils/reward_oracles/n_step_matrix_game.py`. New implementations should
follow the terminal/padding contract above rather than relying on its
environment-specific terminal encoding.

The Stage-Gate MMDP oracle is registered as `stage_gate_mmdp` and is selected
by `src/config/algs/drmaa2c_gt_stage_gate_mmdp.yaml`. It decodes the current stage
from the first agent's one-hot observation in the flattened Gymma state. The
oracle returns zero except when the active final-stage agent selects the final
stage action; it returns `n_agents` for `sum` scalarisation and `1.0` for
`mean`, matching `GymmaWrapper` exactly. Its nonterminal stages are indexed
`0` through `N - 1`; terminal is encoded as `N` and is not an agent or action
index.

## RWARE context oracle

RWARE uses the shared factory with `ground_truth_reward_oracle: rware` and
`env_args.neural_reward_context: true`. Its oracle accepts a third argument,
`context`, containing reward-only physical metadata absent from the stored state.
This metadata is never an actor or critic input. DRMAA2C queries only valid
pre-transition rows, including transitions ending an episode. Padding is skipped.
Existing two-argument tabular oracles remain unchanged.

The oracle returns expected immediate reward, including randomness from request
replacement; it does not necessarily equal each realized stochastic reward.
The difference-reward formula and policy masking are unchanged.
