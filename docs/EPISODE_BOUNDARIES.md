# Episode boundaries and critic targets

Use the defaults for fresh tuning. Both runners keep the reward from the last
action, stop collection at either kind of ending, and record the final
observation. Each episode ends independently within its batch.

| What happened | Include the last reward | Add a discounted successor value by default |
| --- | --- | --- |
| The simulator reports a terminal state | Yes | No |
| Collection stops at a truncation | Yes | Yes |
| Termination and truncation coincide | Yes | No |
| Final observation alone or padding | No action | No |

For example, suppose the last reward is 1, the discount is 0.99 and the
critic predicts 2 for the final observation. The last target is **1** after
a true ending and **2.98** after a cutoff, even if another episode in the
same batch continues. An n-step target that reaches that cutoff uses the
number of steps actually taken to discount the final value.

## Environment behavior

- LBF and RWARE report their own step limits as terminal in version 2.0.0.
  An earlier Gymma `env_args.time_limit` alone is a truncation. The runners
  respect that difference even if there is still food or work left.
- [VMAS](VMAS.md) reports `max_steps` as a truncation. Native and subprocess
  execution follow the same rule for the outer Gymma limit. PettingZoo
  retains the final rewards and available observations at the end of a game.
- StageGate treats the limit alone as a cutoff. A goal reached on that step
  is a true ending. The [LearnMAA2C-GT shaping rule](LEARNMAA2C_GT.md)
  keeps the successor potential at cutoffs.
- SMAC and SMACv2 signal timeouts as cutoffs with `continuing_episode=True`.
  Older adapters that only return a done flag can mark a timeout with
  `info["episode_limit"] = True`.

## Settings and comparisons

- `truncation_as_termination=False` lets learners bootstrap at cutoffs.
  Setting it to `True` stores every episode ending as terminal.
- `add_value_last_step=True` includes the eligible final value for the shared
  n-step targets in IA2C, MAA2C, IPPO, MAPPO, COMA and their variants. Setting
  it to `False` drops that final value. Interior n-step bootstraps still apply.
- IQL, VDN, QMIX, QTRAN and MADDPG use their own target formulas. Their masks
  distinguish a valid action from permission to bootstrap. MADDPG now trains
  on the last action even at a true terminal. PAC keeps its existing horizon
  rule. Reward and return scaling are unchanged. Padded entries can still
  contribute to running statistics. LICA's missing critic update is separate
  and remains unresolved.

Record the revision, both settings and environment horizon when comparing
runs. W&B includes the new setting in the group calculation. Seeds of the
same condition still share a group. Historical groups stay intact.
Use the original revision to reproduce past results (the last fork revision
before this integration was `77fab41`). Neither switch reproduces all previous
behavior. Retune the affected baselines for fresh comparisons.

## Upstream changes and fork integration

The [upstream range](https://github.com/uoe-agents/epymarl/compare/d905e55...fe272a3)
includes six pull requests.

| EPyMARL change | What it brings |
| --- | --- |
| [#92](https://github.com/uoe-agents/epymarl/pull/92) | PettingZoo registration for multi-digit versions |
| [#93](https://github.com/uoe-agents/epymarl/pull/93) | Excludes earlier endings from the longest episode's last value |
| [#101](https://github.com/uoe-agents/epymarl/pull/101) | Separates terminations and truncations, fixes masks, MADDPG, SMAC and PettingZoo final steps |
| [#102](https://github.com/uoe-agents/epymarl/pull/102) | Updates the upstream regression tests |
| [#103](https://github.com/uoe-agents/epymarl/pull/103) | Clarifies the upstream behavior in the README |
| [#94](https://github.com/uoe-agents/epymarl/pull/94) | Fixes rendering, Gymma per-agent observations and SMAClite reset |

This fork also bootstraps at each shorter episode's own cutoff. The standard
runners, native VMAS, GT learners and sampled policy-gradient diagnostics
share the new rules. Use `src/main.py` and the [VMAS presets](VMAS.md) for
new experiments. The historical `experiments/vmas_gt` collector depends on
the runner from its original revision.

When porting a custom learner, use `mask, bootstrap_mask = build_masks(batch)`.
A valid action has both a filled current observation and a filled successor.
Only valid, nonterminal actions permit bootstrapping. Pass both masks to
`train_critic_sequential(..., mask, bootstrap_mask)` in the shared actor-critic
and PPO families. Overrides of `nstep_returns(rewards, mask, bootstrap_mask,
values, nsteps)` need the same argument order. Keep both ending flags in
`EnvStep` when adding an execution backend.
