#!/usr/bin/env python3
"""Preview saved Stage-Gate summary updates; --apply writes them to existing runs."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'artifacts/manifests/stage_gate_tuning_scores.json')
    parser.add_argument('--apply', action='store_true', help='Write score and version to existing W&B summary runs')
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    updates = []
    for config in data['configurations']:
        if config['excluded_reason'] is not None:
            continue
        path = f"{config['entity']}/{config['project']}/{config['run_id']}"
        values = {'stage_gate_mean_eval_return': config['score'],
                  'stage_gate_scoring_version': data['scoring_version']}
        values.update({f'stage_gate_mean_eval_return_seed{i}': seed['score']
                       for i, seed in enumerate(config['seeds'])})
        updates.append((path, values))
        print(f"{config['name']}: {path}: {config['score']:.6f}")
    print(f"{len(updates)} existing summary runs; scoring version {data['scoring_version']}")
    if args.apply:
        import wandb
        api = wandb.Api()
        for path, values in updates:
            run = api.run(path)
            for key, value in values.items():
                run.summary[key] = value
            run.summary.update()
        print('Uploaded summary metrics.')
    else:
        print('Preview only. Add --apply to upload summary metrics.')


if __name__ == '__main__':
    main()
