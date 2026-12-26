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

- For comparisons against the existing set of roughly six to seven tuned baselines, preserve the return-target behavior used during tuning. The legacy n-step actor–critic code can bootstrap after a true terminal transition. Check the learner involved: baseline algorithms use different target implementations.
- Keep corrected boundary handling as an explicit experimental option. Record which setting each result used, and flag a mismatch before treating runs as directly comparable. A project-wide correction would require revisiting the affected baselines' tuning and results. Discuss that cost with me before changing the comparison protocol.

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
