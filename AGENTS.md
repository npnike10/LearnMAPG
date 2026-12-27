## Implementing algorithms

### Scientific assessment

- Identify the method's core idea and assumptions. Trace the objectives, estimators and targets through the training code. State what each learned component predicts.
- For an existing research method, read the original paper and the official implementation when available. Record the upstream commit, flag discrepancies and check what the ablations establish.
- When adapting an existing method, assess whether our framework preserves the mechanism being tested. Show how any material changes affect the equations or learning objectives. Discuss those changes and any scientific uncertainty with me before implementation.

### Implementation

- Inspect related implementations first. Reuse the training loop, controllers, networks and oracles where appropriate. Keep changes to shared code minimal.
- Implement the method as specified and keep it independent of the task. Discuss any necessary core-code change with me before editing. Before using a shortcut or hardcoded exception, briefly explain the tradeoff, including compute cost where relevant, get my explicit approval, and verify that it preserves the intended behavior.
- Use a concise, conventional name, a general algorithm config and the standard training entry point. Distinguish learned and ground-truth variants and specify exactly what each oracle supplies.
- Keep public documentation brief. Include a short training example in the README and reserve detailed explanations of adaptations for the paper or appendix.

### Correctness and validation

- Before training, check the calculations against independent examples. For existing methods with reference code, compare numerical outputs on identical inputs and explain any expected differences.
- Trace the quantities the learner actually uses through an optimizer update, including actor advantages and critic targets where applicable.
- Test intermediate parameter values, limiting cases and expected equivalences to baselines. Check normalization, discounting, time indexing, masks, padding and episode boundaries where relevant.
- Add self-contained regression tests and verify that existing algorithms still behave as intended.

## Working on experiments

- State whether a comparison measures overall algorithm performance or isolates a particular mechanism. Identify confounders and the controls needed to support the claim.
- When debugging a learning failure, explain the leading hypothesis, the comparison that would test it, and what each outcome would tell us. Keep the explanation high-level unless I ask for implementation details.
- For an ablation, state what changes between arms and match the other settings that matter to the claim. Before launching a large comparison, flag any implementation or protocol differences from the baseline that affect interpretation.
- Check the actual training and evaluation paths when a config name is ambiguous. For resumed runs, verify effective settings after checkpoint load.
- Distinguish a diagnostic improvement from an improvement in task performance. Report the task outcome, seed count, and whether the run finished.

## Reward experiments and plots in this project

- For a reward comparison, vary only the training reward. Use the baseline's learner update, tuned hyperparameters, task, and evaluation protocol. Evaluate on the original team reward.
- Before training, check the reward each agent's critic actually receives against the simulator or exact oracle. For policy expectations, use the action probabilities recorded at collection, including masking and exploration. Test cases where the calculation could fail.
- Reuse compatible baseline runs and checkpoints. Verify the baseline run IDs and pair seeds where available. For exploratory tasks, start with one seed and agree on the budget and the threshold for adding seeds before launch. Report comparisons expanded under that rule as exploratory.
- Use vanilla as the baseline. Plot ground-truth marginal and difference rewards together and label them `-GT`. Give learned-reward variants their own comparison with vanilla.
- Keep one current plot per task and comparison under `results/plots/<environment>/`, with the full task name in the title. Use the existing GT filename stem for learned-reward comparisons and append `-learned` before the extension (for example, `2s-9x9-3p-2f-coop.png` and `2s-9x9-3p-2f-coop-learned.png`). For other comparisons, use the full task name in the filename. Link to it from `results/plots/index.md` and update it at the same path as new seeds or checkpoints arrive. Plot mean evaluation return against environment steps, label each method's seed count, and shade one standard deviation across seeds when there are multiple seeds. Archive paired pilots and earlier seed subsets.
- Use the same color for each algorithm across tasks, panels, and live updates. The MAPPO gallery colors are marginal MAPPO-GT `#c46128`, vanilla MAPPO `#426993`, DRMAPPO-GT `#33845f`, and learned DRMAPPO `#884499`. For MAA2C, use marginal MAA2C-GT `#ad432a`, vanilla MAA2C `#39618a`, and DRMAA2C-GT `#29744c`. For other algorithms, use `color_for` in `scripts/analysis/plot_wandb.py` with the canonical algorithm ID. Use the curve color for its shaded band.
- List marginal algorithms first in every legend, followed by the remaining methods. Keep the order within each group consistent across panels and refreshes.

## Episode boundaries in baseline comparisons

- For fresh tuning and comparisons use the [episode boundary defaults](docs/EPISODE_BOUNDARIES.md). Keep the last reward, stop bootstrapping at true terminations and retain the successor value at collection cutoffs. Respect the simulator's own ending flags.
- Record the Git revision, `truncation_as_termination` (default `False`) and, for the shared n-step learners, `add_value_last_step` (default `True`). Match these settings and the environment horizon across methods. Flag any mismatch before comparing runs.
- Retune affected baselines under the new rules. Keep older results separate. To reproduce a historical run use its original revision and settings. Neither switch restores every legacy target calculation.

## Git

- Commit reusable code, required configuration, self-contained regression tests for supported features, and project guidance.
- Keep test-only environments, their adapters, and their configurations out of Git.
- Give each study an ignored `results/<study>/` directory for prototypes, ad hoc tests, internal reports, numerical results, logs, and model weights. Keep existing and future plots in their agreed locations, including `results/plots/` for the shared gallery.
- Keep shared exclusions in `.gitignore` consistent across active branches and machines.
- Use separate branches and worktrees for concurrent editing tasks. Never switch branches in another agent’s active worktree.
- Coordinate updates to shared branches. Have one agent integrate changes at a time, fetching and reconciling the latest remote changes before integration.
- Stage explicit paths. Review the staged diff before committing and every outgoing commit before pushing. Check tracked files for embedded results and dependencies on local files.
- After pushing, verify that the local and remote branch tips match and that all intended changes are present.
- Verify the revision and local changes in use on each machine. Propagate relevant updates before new runs.
- Retire temporary branches and worktrees after checking for active jobs, references, and unique files, including ignored files.

## Running experiments

- When I already have an interactive allocation, give me a short command to run inside it. Submit scheduler jobs only when I ask.
- Keep one-off launchers outside the repo unless I ask to retain them.
- Preserve the project's W&B naming and grouping conventions. Seed replicates of the same experimental condition should share a group. Use the individual run display name for seed or replicate labels. When changing a launcher or logger, verify that replicate-specific fields do not split the group.

## Paper tuning

- Keep the [reproduction guide](docs/reproduction.md) and paper appendix aligned on each environment’s task, observations, rewards, episode boundaries, seeds and metrics. For the public release, include the exact final commands, settings and versions so readers can reproduce the runs without internal tooling or W&B history.
- Use [the tuning guide](tuning/README.md) and the `Marginal-Rewards` W&B project. Prepare and verify a standalone sweep YAML for user review. Leave sweep creation, agent startup, hardware qualification and training launches to the user.
- For remote launch instructions, start with tmux on the training host. Use one session per sweep and one window per agent. Include how to detach and reattach without launching duplicate agents.
- Before each new algorithm or family, discuss the representative task, reference horizon T, matched configuration budget, search distributions, fixed settings and seed blocks. Evaluate original team performance. Keep tuning and final seed blocks disjoint.
- Explicitly review horizon-dependent behaviour, including reward mixing, warmup and freezing in learned marginal methods, entropy or learning-rate schedules and epsilon annealing in QMIX. Check the actual code, including schedules expressed in absolute steps. Keep the full T semantics when tuning ends early. Discuss any later horizon extensions and schedule changes before running them.
- Keep the two seeds of a configuration on one host. Record the revision, settings, actual training steps and asynchronous decisions. Treat failed, duplicate, interrupted and incomplete studies as requiring review. Never silently replace a configuration or promote a partial result.

## Speeding up environments

- Establish the reference simulator, version, execution mode and MARL implementation before optimizing.
- Trace the actual training, evaluation and checkpoint paths. Verify effective behavior even when configuration names suggest otherwise.
- Prefer shared implementations over duplicated logic. Minimize behavioral changes, even when that requires a small, reviewed core refactor.
- Keep optimizations algorithm-independent. Respect configured rollout sizes, update frequency, exploration schedules and evaluation budgets.
- Preserve simulator dynamics, observation and state construction, action semantics, masks, reward aggregation and environment statistics.
- Check random streams, reset distributions, recurrent states, action sampling and greedy versus stochastic evaluation.
- Verify early termination, truncation, final observations, padding, bootstrap targets and environment-step accounting.
- For batching or parallelization, test cross-world effects, completed environments, correlated resets and unintended changes in sampling.
- Distinguish native simulator behavior from changes introduced by our implementation. Discuss intentional differences and their experimental consequences before adopting them.
- Compare against independent simulator calls and original MARL execution on identical inputs. Check intermediate quantities through learner updates.
- Include adversarial cases and negative controls that demonstrate the tests catch plausible implementation errors.
- Require reproducible correctness evidence before relying on accelerated experiments. Similar learning curves alone are insufficient.
- Benchmark matched workloads. Report simulation throughput, end-to-end speed and resource consumption separately.
- Document supported configurations, limitations and numerical discrepancies. Keep the original execution path available for comparison.

This guidance applies across VMAS, Overcooked, SMAC, LBF, RWARE and future environment optimizations.
