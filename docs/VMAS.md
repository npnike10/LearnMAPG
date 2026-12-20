# Native VMAS batches in ParallelRunner

Use `--config=mappo_vmas`, `--config=maa2c_vmas`, or `--config=drmappo_vmas`
with Gymma and a registered `vmas-<scenario>` key. Each preset selects native
execution and keeps the corresponding algorithm's learner settings. The
DRMAPPO preset uses its learned reward model. For example, run MAPPO on CPU
with the configured rollout size.

```sh
python src/main.py --config=mappo_vmas --env-config=gymma with \
  env_args.key=vmas-simple_spread \
  env_args.time_limit=100 use_cuda=False seed=42
```

To compare with one worker per world, override `parallel_backend=subprocess`.
The generic algorithm configs and the episode runner are unchanged. Native
execution uses `runner=parallel` and `parallel_backend=vmas` to create one
unwrapped VMAS environment with `num_envs=batch_size_run`.

All three presets collect, store and train on 10 episodes per learner call.
For a 20-episode update, set `batch_size_run=20 batch_size=20 buffer_size=20`
together. A 10-episode buffer would overwrite the first half of a 20-episode
rollout. Doubling all three sizes halves the number of learner calls per
episode. Keep the same sizes for tuning and final runs.

Off-policy algorithms such as QMIX have different replay settings. Switching
an episode runner to `runner=parallel parallel_backend=vmas` selects native
execution with one world by default. Increasing `batch_size_run` collects
more episodes before each replay update. This changes the number of updates
per environment step and how often the policy is refreshed.

## Ground-truth MAPPO rewards

For a fresh comparison, use the same `src/main.py` command for each method
and change only `--config`. Keep the task options, horizon, seed, reward
aggregation, evaluation schedule and any tuned MAPPO overrides identical.

| Preset | Reward supplied to each agent's critic |
| --- | --- |
| `marginal_mappo_gt_vmas` | Keep that agent's action and average the team reward over the other agents' policies. |
| `mappo_vmas` | Use the team reward directly. |
| `drmappo_gt_vmas` | Subtract the expected team reward when only that agent's action varies. |

```sh
python src/main.py --config=marginal_mappo_gt_vmas --env-config=gymma with \
  env_args.key=vmas-dispersion env_args.time_limit=50 use_cuda=False seed=42
```

Both GT presets use the native backend, the masked categorical policy
recorded at collection and the existing MAPPO-GT learner update. Each
transition stores its team reward and the per-agent training rewards.
PPO updates the running team statistics once per batch. With reward
standardisation enabled, it divides both variants by the team standard
deviation and subtracts the team mean before scaling only for marginal
rewards. All epochs use the same collected rewards. Training returns,
periodic evaluation and checkpoint evaluation use the original team
reward. Evaluation skips all counterfactual calculations.

The supported VMAS 1.5.2 keys have the prefix `vmas-` followed by
`dispersion`, `dropout`, `simple`, `simple_adversary`, `simple_crypto`,
`simple_push`, `simple_reference`, `simple_speaker_listener`, `simple_spread`,
`simple_tag` or `simple_world_comm`. The default aggregation sums **all**
native agent rewards. This includes repeated shared rewards and, on mixed
tasks, rewards for opposing roles. All policy-controlled roles optimize
that common objective. Check that this is the desired experiment before
comparing results with competitive benchmarks.

Use these presets for new runs. The older `experiments/vmas_gt/train.py`
launcher uses a previous runner interface. Keep historical jobs on their
original revision. Study-specific resets, reward scales, scenario overrides
and tuning do not automatically carry over to the new presets.

### Cost and verification

GT training keeps one live rollout environment. It also creates a reference
environment of a different size to identify per-world tensors. Temporary
copies of the pre-action state run native counterfactuals without advancing
the live simulator or its random stream. Each step checks the oracle's
executed team reward against the live reward.

Difference rewards vary one action at a time. Marginal rewards can require
exponentially many joint actions. The oracle combines equal food-contact
patterns in Dispersion and equivalent adversary contacts in World Comm.
For Dropout and Simple Spread it integrates success probabilities, effort,
nearest distances and collisions using positions and actions from VMAS.
These expectations use the complete policy distribution. Floating-point
rounding can differ from enumerating native float32 sums, especially for
larger teams in Simple Spread. Tasks such as Simple Tag still require
enumerating teammate actions. Check throughput before increasing team size.

To add a scenario, validate its one-step rewards against public VMAS on
the original batch size before adding it to `SUPPORTED` in
[`vmas.py`](../src/utils/reward_oracles/vmas.py). Check that copying or
regrouping worlds preserves reward-relevant randomness and collision
behavior. Check both conditional expectations, including contacts, masked
actions and any task options used in the experiment. Verify the actual
critic inputs and team evaluation with the intended aggregation.
Unsupported GT scenarios raise an error during training.

## Simulator contract

The reference is public VMAS 1.5.2 on CPU, tested with Python 3.12.8, PyTorch
2.8.0, Gym 0.26.2, Gymnasium 1.2.0 and NumPy 2.3.2. Install the VMAS dependency
from `env_requirements.txt` with `pip install 'vmas[gymnasium]==1.5.2'` for
both paths. Recheck the simulator tests before changing versions.

* Use VMAS flat discrete actions. Each agent has a prefix of legal actions,
  followed by unavailable padding up to the largest action count. VMAS handles
  the mapping to physical and communication actions. Observations are flattened
  in space order, zero-padded per agent and concatenated in agent order for
  the state. Common rewards use the Gymma sum or mean over agent rewards,
  including repeated shared rewards. Individual rewards retain agent order.
* The simulator runs on CPU. The batch goes to EPyMARL's configured device.
  CUDA policy execution and rendering were not verified. Continuous or
  multidiscrete actions, simulator gradients, pretrained wrappers, neural
  reward contexts and simulator wrapper overrides are unsupported. Gymma
  replay saving is a no-op on both paths.
* Pass scenario options through `env_args`. Use `env_args.time_limit` for the
  Gymma horizon. VMAS's own `max_steps` can end a rollout earlier. The runner
  preserves the tuned legacy boundary convention. As in Gymma VMAS, both
  termination and truncation end an episode and enter replay as terminal
  because VMAS supplies no top-level `episode_limit` flag. The legacy n-step
  learners can still bootstrap after terminal transitions. No target
  correction is included here.

## Reproducing a native rollout

Construct the independent simulator once with the same scenario, options,
seed and batch size. VMAS performs an initial reset inside the constructor.
Call a full reset once per training or evaluation batch, in execution order,
without reseeding. For a scenario that randomizes world construction, seed
Python, NumPy and PyTorch before importing VMAS in a fresh process. VMAS
captures these streams at import and applies the constructor seed at its
first reset. This example starts with all worlds active and uses action zero.
During replay, supply the recorded actions and the cumulative finished mask
from previous steps.

```python
import random
import numpy as np
import torch

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
import vmas

env = vmas.make_env(
    "simple_spread", num_envs=10, seed=42, device="cpu",
    continuous_actions=False, dict_spaces=False, terminated_truncated=True,
)
obs, infos = env.reset(return_info=True)
actions = torch.zeros(env.num_envs, env.n_agents, dtype=torch.long)
finished = torch.zeros(env.num_envs, dtype=torch.bool)
joint = actions.clone()
joint[finished] = 0
obs, rewards, terminated, truncated, infos = env.step(list(joint.split(1, dim=1)))
```

Keep each row's last transition, final observation, final statistics and
EPyMARL's sampled action on that observation. Only continuing rows contribute
further experience, returns or environment steps. VMAS still advances every
world until the last episode ends. Subsequent actions for finished rows are
zero, a legal discrete index that can have physical or communication effects.
Discard their subsequent outputs. Reset all worlds together.

Native batches have different randomness and can have different trajectories
from subprocess workers seeded with `seed + worker_index`. In particular,
`simple_speaker_listener` can draw one goal for an entire batch. In `balance`,
collision checks can depend on other worlds, including a finished world.
These effects occur in direct VMAS. Keep the backend, batch size and completed
row convention fixed across methods in a comparison. Treat a backend change
as an experimental change.

VMAS 1.5.2 shares a mutable random-state list between instances. The backend
temporarily installs its own seeded stream around simulator calls and restores
the previous stream. This supports interleaved runners in a single thread.
Concurrent threaded calls into VMAS are unsupported. The learner's Python,
NumPy and PyTorch streams remain separate.

## Evaluation and verification

MAPPO, MAA2C and DRMAPPO use the `soft_policies` selector, which samples
categorical actions even with `test_greedy=True`. Evaluation never advances
`t_env`. It does consume simulator and action draws. Keep the same evaluation
schedule across methods. The VMAS presets leave `test_initial=False`.
With `test_initial=True`, both runners log a complete evaluation of the
untrained policy at step zero. Each subsequent score uses only episodes
from the policy evaluated at that step.

Training and checkpoint evaluation both count `test_nepisode` in episodes.
For an exact budget, use a multiple of `batch_size_run`. EPyMARL rounds down
to whole batches with a minimum of one batch. For example, 100 episodes take
10 calls with 10 worlds or 5 calls with 20 worlds.

Loading a checkpoint with `evaluate=True` or `save_replay=True` starts a fresh
simulator stream. Earlier versions ran `test_nepisode` whole batches in this
path, logging several means at the same training step. The corrected loop
uses the same budget as periodic evaluation for both parallel backends.

Run the focused tests from the repository root.

```sh
OMP_NUM_THREADS=1 python -m pytest -q tests/test_parallel_runner.py \
  tests/test_vectorized_vmas.py tests/test_vmas_learning.py tests/test_vmas_gt.py
```

The direct simulator checks cover complete joint actions, padding, rewards,
statistics, dictionary observations, early finishes, timeouts, reset
correlations and collisions.
The learning test uses singleton `simple_spread`, where the reset draws
align, to compare the full collection, replay, learner update and evaluation
against subprocess execution. For larger batches, compare MARL code on
replayed identical observations and rewards. Equal seeds alone do not align
native and subprocess trajectories.
