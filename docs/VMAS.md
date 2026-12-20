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
  multidiscrete actions, simulator gradients, pretrained wrappers, reward
  oracle contexts and simulator wrapper overrides are unsupported. Gymma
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
categorical actions even with `test_greedy=True`. Training-time evaluation
uses the configured episode count rounded down to whole batches, with at
least one batch. Evaluation never advances `t_env`.

When loading a checkpoint with `evaluate=True` or `save_replay=True`, the
shared EPyMARL loop starts a fresh simulator stream and runs the adjusted
`test_nepisode` **batches**. With 20 worlds and `test_nepisode=100`, this
evaluates 2,000 episodes and logs 20 separate 100-episode means at the same
training step. The project's W&B logger sends only the last mean. This
applies to both parallel backends. Periodic evaluation during training
uses 100 episodes in this example, including when resuming training.

Run the focused tests from the repository root.

```sh
OMP_NUM_THREADS=1 python -m pytest -q tests/test_parallel_runner.py \
  tests/test_vectorized_vmas.py tests/test_vmas_learning.py
```

The direct simulator checks cover complete joint actions, padding, rewards,
statistics, dictionary observations, early finishes, timeouts, reset
correlations and collisions.
The learning test uses singleton `simple_spread`, where the reset draws
align, to compare the full collection, replay, learner update and evaluation
against subprocess execution. For larger batches, compare MARL code on
replayed identical observations and rewards. Equal seeds alone do not align
native and subprocess trajectories.
