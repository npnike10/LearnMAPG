#!/usr/bin/env python3
"""Create DrMAA2C's soft-only sweep, record its ID, and run 30 trials."""
import json
import os
from pathlib import Path
import sys

import wandb
import yaml

ROOT = Path(__file__).resolve().parents[2]


def main():
    plan_file = ROOT / 'configs/analysis/stage_gate_tuning_comparison.json'
    plan = json.loads(plan_file.read_text())
    existing = plan['algorithms']['drmaa2c_gt']['soft']
    if existing:
        raise SystemExit(f"Soft-only sweep already recorded: {existing}. "
                         "Check its progress before starting another agent.")
    config = yaml.safe_load((ROOT / 'src/search.config.wandb.drmaa2c_gt_stage_gate_mmdp.yaml').read_text())
    algorithm = yaml.safe_load((ROOT / 'src/config/algs/drmaa2c_gt_stage_gate_mmdp.yaml').read_text())
    if 'target_update_interval_or_tau' in config['parameters'] or algorithm['target_update_interval_or_tau'] != .01:
        raise SystemExit('Expected fixed soft target updates, tau=0.01')
    # Fail on missing authentication before creating a sweep.
    try:
        wandb.Api()
    except wandb.errors.UsageError as exc:
        raise SystemExit(f"W&B authentication unavailable: {exc}") from None
    os.chdir(ROOT)
    sweep_id = wandb.sweep(config, entity=plan['entity'], project=plan['project'])
    plan['algorithms']['drmaa2c_gt']['soft'] = sweep_id
    plan_file.write_text(json.dumps(plan, indent=2) + '\n')
    path = f"{plan['entity']}/{plan['project']}/{sweep_id}"
    print(f"Created {path}; recorded in {plan_file}", flush=True)
    os.environ['SWEEP_NUM_SEEDS'] = str(plan['expected_seeds_per_trial'])
    os.execv(sys.executable, [sys.executable, '-m', 'wandb', 'agent', '--count',
                            str(plan['expected_trials_per_cohort']), path])


if __name__ == '__main__':
    main()
