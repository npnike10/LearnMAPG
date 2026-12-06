## Implementing algorithms

- Implement the method as specified and keep it independent of the task. Before using any shortcut or hardcoded exception, briefly explain it, get my explicit approval, and verify that it preserves the intended behavior.

## Working on experiments

- When debugging a learning failure, explain the leading hypothesis, the comparison that would test it, and what each outcome would tell us. Keep the explanation high-level unless I ask for implementation details.
- For an ablation, state what changes between arms. Match the other settings that matter to the claim, and flag differences that affect interpretation.
- Check the actual training and evaluation paths when a config name is ambiguous. For resumed runs, verify effective settings after checkpoint load.
- Distinguish a diagnostic improvement from an improvement in task performance. Report the task outcome, seed count, and whether the run finished.
- When comparing against repo baselines, call out implementation differences that could affect the comparison before launching a large experiment.

## Episode boundaries in baseline comparisons

- For comparisons against the existing set of roughly six to seven tuned baselines, preserve the return-target behavior used during tuning. The legacy n-step actor–critic code can bootstrap after a true terminal transition. Check the learner involved: baseline algorithms use different target implementations.
- Keep corrected boundary handling as an explicit experimental option. Record which setting each result used, and flag a mismatch before treating runs as directly comparable. A project-wide correction would require revisiting the affected baselines' tuning and results. Discuss that cost with me before changing the comparison protocol.

## Running experiments

- When I already have an interactive allocation, give me a short command to run inside it. Submit scheduler jobs only when I ask.
- Keep one-off launchers outside the repo unless I ask to retain them.
- Preserve the project's W&B naming and grouping conventions. Seed replicates of the same experimental condition should share a group. Use the individual run display name for seed or replicate labels. When changing a launcher or logger, verify that replicate-specific fields do not split the group.
