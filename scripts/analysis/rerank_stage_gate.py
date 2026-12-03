#!/usr/bin/env python3
"""Re-rank the locally saved 1.5M Stage-Gate sweep summaries and seed curves."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
from stage_gate_tuning_metric import score_curve, select_checkpoints, SCORING_VERSION, BUDGET, CHECKPOINTS, MAX_CHECKPOINT_DISTANCE
from wandb.sdk.internal import datastore
from wandb.proto import wandb_internal_pb2
from plot_wandb import read_run

SOURCES = [ROOT / 'wandb', ROOT / 'results/sweep_archives']
METHODS = ('maa2c_stage_gate_mmdp', 'learnmaa2c_gt_stage_gate_mmdp')
HPARAMS = ('lr', 'entropy_coef', 'hidden_dim', 'q_nstep', 'target_update_interval_or_tau')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-from-logs', action='store_true', help='Rebuild the portable curve archive from local W&B logs')
    args = parser.parse_args()
    archive = ROOT / 'artifacts/data/stage_gate_tuning_curves.json.gz'
    if not archive.exists() and not args.refresh_from_logs:
        parser.error("Supply a local curve archive or use --refresh-from-logs with local sweep logs")
    archive.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / 'artifacts/manifests').mkdir(parents=True, exist_ok=True)
    curves = {}
    paths = {}
    if archive.exists() and not args.refresh_from_logs:
        expected = json.loads((ROOT / 'artifacts/manifests/stage_gate_curve_archive.json').read_text())['sha256']
        if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
            raise ValueError('Curve archive checksum does not match its manifest')
        payload = json.loads(gzip.decompress(archive.read_bytes()))
        summaries, metadata, curves = payload['summaries'], payload['metadata'], payload['curves']
    else:
        for root in SOURCES:
            for p in root.rglob('run-*.wandb'):
                paths.setdefault(p.stem[4:], []).append(p)
        metadata = {}
        for rid, candidates in paths.items():
            try:
                store = datastore.DataStore()
                store.open_for_scan(str(candidates[0]))
                try:
                    while (raw := store.scan_data()) is not None:
                        record = wandb_internal_pb2.Record()
                        record.ParseFromString(raw)
                        if record.WhichOneof('record_type') == 'run':
                            run = record.run
                            metadata[rid] = {"name": run.display_name, "sweep_id": run.sweep_id,
                                             "entity": run.entity, "project": run.project}
                            break
                finally:
                    store.close()
            except Exception:
                pass
        summaries = []
        for run_id, candidates in sorted(paths.items()):
            for p in candidates:
                cfg_file = p.parent / 'files/config.yaml'
                summary_file = p.parent / 'files/wandb-summary.json'
                try:
                    if cfg_file.exists():
                        raw = yaml.safe_load(cfg_file.read_text()) or {}
                        config = {k: v['value'] for k, v in raw.items() if isinstance(v, dict) and 'value' in v}
                    else:
                        _, config, _ = read_run(p)
                except (OSError, ValueError, AssertionError, yaml.YAMLError):
                    continue
                if (config.get('name') not in METHODS or config.get('env-config') != 'stage_gate_mmdp'
                        or config.get('env_args.n_agents') != 10 or config.get('t_max') != 1_500_000
                        or 'num_seeds' not in config):
                    continue
                try:
                    old = json.loads(summary_file.read_text()).get('steps_to_target')
                except (OSError, ValueError):
                    old = None
                summaries.append((run_id, config, old))
                break

    results = {method: [] for method in METHODS}
    excluded = {method: [] for method in METHODS}
    audit = {"scoring_version": SCORING_VERSION, "budget": BUDGET,
             "checkpoints": CHECKPOINTS, "max_checkpoint_distance": MAX_CHECKPOINT_DISTANCE,
             "configurations": []}
    for run_id, config, old in summaries:
        method = config['name']
        ids, seeds = config.get('seed_run_ids'), config.get('seeds')
        reason = None
        scores = []
        seed_details = []
        if not isinstance(ids, list) or not isinstance(seeds, list) or len(ids) != config['num_seeds'] or len(seeds) != len(ids) or len(set(ids)) != len(ids) or len(set(seeds)) != len(seeds):
            reason = 'missing or invalid complete seed-run mapping'
        else:
            for seed_id, seed in zip(ids, seeds):
                if seed_id not in paths and seed_id not in curves:
                    reason = f'missing seed run {seed_id}'
                    break
                try:
                    if seed_id in curves:
                        child_config = curves[seed_id]['config']
                        history = curves[seed_id]['history']
                        source = curves[seed_id]['source']
                    else:
                        _, child_config, history = read_run(paths[seed_id][0], 'test_return_mean')
                        source = str(paths[seed_id][0].relative_to(ROOT))
                        curves[seed_id] = {'config': child_config, 'history': history, 'source': source}
                    if child_config.get('seed') != seed or child_config.get('env_args', {}).get('key') != 'StageGateMMDP-v0':
                        raise ValueError('seed or environment mismatch')
                    if any(child_config.get(key) != config.get(key) for key in HPARAMS):
                        raise ValueError('sweep and seed hyperparameters differ')
                    selected = select_checkpoints(history)
                    score = score_curve(history)
                    scores.append(score)
                    seed_details.append({"run_id": seed_id, "seed": seed, "score": score,
                                         "source": source,
                                         "selected_evaluations": selected})
                except Exception as exc:
                    reason = f'seed {seed_id}: {exc}'
                    break
        audit['configurations'].append({"run_id": run_id, **metadata.get(run_id, {}),
            "method": method, "hyperparameters": {k: config.get(k) for k in HPARAMS},
            "old_steps_to_target": old, "excluded_reason": reason,
            "score": None if reason else sum(scores) / len(scores), "seeds": seed_details})
        if reason:
            excluded[method].append((run_id, old, reason))
        else:
            results[method].append((sum(scores)/len(scores), run_id, old, config, scores))

    lines = ['# Stage-Gate tuning re-ranking', '',
        'The original 10-agent, 1,500,000-step sweep runs are grouped by their sweep-summary run IDs and recorded seed-run IDs. The original return is `test_return_mean`. Scores average 149 equally spaced checkpoints (10,000 through 1,490,000 steps), using the nearest actual logged evaluation within 5,000 steps of each checkpoint (ties choose the earlier step). Evaluations must be distinct and within the training budget. Each seed is scored first, then seeds receive equal weight. No smoothing, interpolation, post-budget data, or partial seed sets are used. The accompanying JSON records every selected evaluation and its actual timestep.', '',
        'The old winner is the lowest recorded `steps_to_target` among all locally available sweep summaries with that metric, including configurations excluded from the new ranking. Hyperparameters are the values recorded by each sweep; target values ≤1 are soft updates, values >1 are hard updates.', '']
    for method in METHODS:
        ranked = sorted(results[method], key=lambda row: (-row[0], row[1]))
        old_candidates = [(old, run_id) for run_id, cfg, old in summaries if cfg['name'] == method and isinstance(old, (int, float))]
        old_winner = min(old_candidates) if old_candidates else None
        lines.extend([f'## {method}', '', f'Old winner: {old_winner[1]} ({old_winner[0]:.3f} steps)' if old_winner else 'Old winner: unavailable'])
        if ranked:
            lines.append(f'New winner: {metadata.get(ranked[0][1], {}).get("name", ranked[0][1])} ({ranked[0][1]}); ' + ('unchanged.' if old_winner and old_winner[1] == ranked[0][1] else 'changed.' if old_winner else 'change cannot be determined.'))
        else:
            lines.append('New winner: unavailable (no complete configurations).')
        lines.extend(['', '| Rank | Sweep run | Mean return | Seed scores | Old steps | Target | lr | entropy | hidden | n-step |', '|---:|---|---:|---|---:|---|---:|---:|---:|---:|'])
        for rank, (score, rid, old, c, scores) in enumerate(ranked, 1):
            display = metadata.get(rid, {}).get('name', rid) + f' ({rid})'
            target = c.get('target_update_interval_or_tau')
            style = 'soft' if isinstance(target, (int, float)) and target <= 1 else 'hard' if isinstance(target, (int, float)) else 'unknown'
            lines.append(f'| {rank} | {display} | {score:.4f} | {", ".join(f"{v:.4f}" for v in scores)} | {old:.1f} | {style} ({target}) | {c.get("lr")} | {c.get("entropy_coef")} | {c.get("hidden_dim")} | {c.get("q_nstep")} |' if old is not None else f'| {rank} | {display} | {score:.4f} | {", ".join(f"{v:.4f}" for v in scores)} | unavailable | {style} ({target}) | {c.get("lr")} | {c.get("entropy_coef")} | {c.get("hidden_dim")} | {c.get("q_nstep")} |')
        lines.extend(['', 'Excluded configurations:', ''])
        lines.extend(f'- `{rid}`: {reason} (old score: {old})' for rid, old, reason in excluded[method])
        if not excluded[method]: lines.append('- None.')
        lines.append('')
    lines.extend(['## Saving scores to W&B', '',
        'The JSON file records the scoring version, run display names, sweep IDs, seed scores, exclusions, and every selected evaluation. Recompute with `python scripts/analysis/rerank_stage_gate.py`.', '',
        'Preview updates with `python scripts/analysis/upload_stage_gate_scores.py`. Add `--apply` to write `stage_gate_mean_eval_return`, per-seed scores, and `stage_gate_scoring_version` to the existing sweep-summary runs. This requires W&B credentials and write access. It adds summary fields; the historical sweep objective remains `steps_to_target`. In the sweep runs table, add the new score column and sort descending. No new sweep or training is needed.', ''])
    if args.refresh_from_logs or not archive.exists():
        for _, config, _ in summaries:
            config.pop('_wandb', None)
        for curve in curves.values():
            curve['config'].pop('_wandb', None)
        needed = {rid for rid, _, _ in summaries} | set(curves)
        payload = {'summaries': summaries, 'metadata': {k: v for k, v in metadata.items() if k in needed}, 'curves': curves}
        archive.write_bytes(gzip.compress(json.dumps(payload, sort_keys=True).encode(), mtime=0))
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    manifest = {'file': str(archive.relative_to(ROOT)), 'sha256': checksum,
                'description': 'Original unsmoothed test_return_mean curves and full training configs used in the Stage-Gate re-ranking',
                'curve_count': len(curves), 'scoring_version': SCORING_VERSION}
    (ROOT / 'artifacts/manifests/stage_gate_curve_archive.json').write_text(json.dumps(manifest, indent=2) + '\n')
    audit['curve_archive_sha256'] = checksum
    lines.extend(['## Offline reproduction', '',
        'Run `python scripts/analysis/rerank_stage_gate.py` to reproduce this report from the local curve archive under `artifacts/data/`, without W&B credentials or original log directories. Its SHA-256 checksum is recorded in `artifacts/manifests/stage_gate_curve_archive.json`. Use `--refresh-from-logs` only to intentionally rebuild the archive from local source logs.', ''])
    text = '\n'.join(lines).rstrip() + '\n'
    out = ROOT / 'docs/hyperparameter_selection.md'
    out.write_text(text)
    (ROOT / 'artifacts/manifests/stage_gate_tuning_scores.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(text)
    print(f'Wrote {out}', file=sys.stderr)


if __name__ == '__main__':
    main()
