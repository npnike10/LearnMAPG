#!/usr/bin/env python3
"""Recompute a common score for mixed/soft Stage-Gate tuning sweeps."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from stage_gate_tuning_metric import (BUDGET, CHECKPOINTS, MAX_CHECKPOINT_DISTANCE,
                                      SCORING_VERSION, select_checkpoints)
HPARAMS = ('lr', 'entropy_coef', 'hidden_dim', 'q_nstep', 'target_update_interval_or_tau')
METHODS = {'maa2c': 'actor_critic_learner', 'learnmaa2c_gt': 'learnmaa2c_gt_learner',
           'drmaa2c_gt': 'drmaa2c_gt_learner'}


def canonical(value):
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in value.items() if k not in {'seed', '_wandb'}}
    if isinstance(value, list):
        return [canonical(v) for v in value]
    return value


def collect(api, plan):
    """Read-only download. Seed identities come from each trial's saved mapping."""
    trials, children, seen = [], {}, set()
    entity, project = plan['entity'], plan['project']
    for method, cohorts in plan['algorithms'].items():
        for cohort in ('mixed', 'soft'):
            sweep_id = cohorts[cohort]
            sweep = api.sweep(f'{entity}/{project}/{sweep_id}')
            for run in sweep.runs:
                if run.id in seen:
                    raise ValueError(f'Duplicate trial {run.id} in sweep plan')
                seen.add(run.id)
                config = {k: v for k, v in dict(run.config).items() if k != '_wandb'}
                trial = dict(run_id=run.id, name=run.name, state=run.state,
                             entity=entity, project=project, method=method, cohort=cohort,
                             sweep_id=sweep_id, config=config,
                             original_metric=sweep.config.get('metric'), source_commit=getattr(run, 'commit', None), seed_errors={})
                trials.append(trial)
                for rid in config.get('seed_run_ids', []):
                    if rid in children:
                        continue
                    try:
                        child = api.run(f'{entity}/{project}/{rid}')
                        history = [[r.get('_step'), r.get('test_return_mean')] for r in
                                   child.scan_history(keys=['_step', 'test_return_mean'])]
                        children[rid] = dict(run_id=rid, name=child.name, state=child.state,
                            source_commit=getattr(child, 'commit', None),
                            config={k: v for k, v in dict(child.config).items() if k != '_wandb'},
                            history=history)
                    except Exception as exc:
                        trial['seed_errors'][rid] = str(exc)
                print(f"Downloaded {method}/{cohort}: {run.name} ({run.id})", file=sys.stderr)
    return dict(plan=plan, trials=trials, children=children)


def score_trial(trial, children, plan):
    result = {k: trial[k] for k in ('run_id', 'name', 'state', 'entity', 'project',
                                   'method', 'cohort', 'sweep_id', 'original_metric')}
    result.update(score=None, excluded_reason=None, seeds=[], hyperparameters={})
    try:
        cfg, count = trial['config'], plan['expected_seeds_per_trial']
        ids, seeds = cfg.get('seed_run_ids'), cfg.get('seeds')
        if trial['state'] != 'finished':
            raise ValueError(f"trial state is {trial['state']}")
        if (not isinstance(ids, list) or not isinstance(seeds, list) or
                len(ids) != count or len(seeds) != count or cfg.get('num_seeds') != count or
                len(set(ids)) != count or len(set(seeds)) != count):
            raise ValueError('missing/invalid complete seed mapping')
        reference = None
        for rid, seed in zip(ids, seeds):
            if rid not in children:
                raise ValueError(f'missing seed {rid}')
            child = children[rid]
            c, env = child['config'], child['config'].get('env_args', {})
            if child['state'] != 'finished':
                raise ValueError(f"seed {rid} state is {child['state']}")
            if (c.get('seed') != seed or c.get('env') != 'gymma' or
                    env.get('key') != 'StageGateMMDP-v0' or env.get('n_agents') != plan['n_agents'] or
                    c.get('learner') != METHODS[trial['method']] or c.get('t_max') != BUDGET):
                raise ValueError(f'seed {rid}: task, algorithm, seed, or budget mismatch')
            if (env.get('time_limit') != plan['time_limit'] or
                    c.get('test_nepisode') != plan['test_nepisode'] or
                    c.get('test_greedy') != plan['test_greedy']):
                raise ValueError(f'seed {rid}: evaluation protocol mismatch')
            if not c.get('common_reward') or c.get('reward_scalarisation') != 'sum':
                raise ValueError(f'seed {rid}: expected original summed task return')
            for key in HPARAMS:
                if key in cfg and cfg[key] != c.get(key):
                    raise ValueError(f'seed {rid}: summary/child mismatch for {key}')
            if trial['cohort'] == 'soft' and c.get('target_update_interval_or_tau') != .01:
                raise ValueError(f'seed {rid}: soft cohort requires tau=0.01')
            comparable = canonical(c)
            if reference is not None and comparable != reference:
                raise ValueError('replicates differ in configuration beyond seed')
            reference = comparable
            selected = select_checkpoints(child['history'])
            score = sum(p['return'] for p in selected) / len(selected)
            result['seeds'].append(dict(run_id=rid, seed=seed, score=score,
                                        selected_evaluations=selected))
            result['hyperparameters'] = {k: c.get(k) for k in HPARAMS}
            result['effective_config'] = c
        result['score'] = sum(s['score'] for s in result['seeds']) / count
    except (ValueError, TypeError, KeyError) as exc:
        result['excluded_reason'] = str(exc)
    return result


def compare(snapshot):
    plan = snapshot['plan']
    configs = [score_trial(t, snapshot['children'], plan) for t in snapshot['trials']]
    usage = Counter(rid for t in snapshot['trials'] for rid in t['config'].get('seed_run_ids', []))
    for c in configs:
        if any(usage[s['run_id']] > 1 for s in c['seeds']):
            c['score'], c['excluded_reason'] = None, 'seed run reused across trials'
    ready, counts = True, {}
    for method in plan['algorithms']:
        for cohort in ('mixed', 'soft'):
            rows = [c for c in configs if c['method'] == method and c['cohort'] == cohort]
            valid = sum(c['score'] is not None for c in rows)
            counts[f'{method}/{cohort}'] = dict(observed=len(rows), eligible=valid)
            ready &= len(rows) == valid == plan['expected_trials_per_cohort']
    return dict(scoring_version=SCORING_VERSION, budget=BUDGET, checkpoints=CHECKPOINTS,
                max_checkpoint_distance=MAX_CHECKPOINT_DISTANCE,
                ready_for_final_selection=ready, counts=counts, configurations=configs)


def report(result):
    lines = ['# Combined Stage-Gate tuning comparison', '',
        'Status: ' + ('COMPLETE' if result['ready_for_final_selection'] else 'PROVISIONAL — planned trial/seed sets are incomplete'), '',
        'All scores are recomputed from original test_return_mean histories using nearest_eval_v1, regardless of the metric logged by the sweep. Seeds receive equal weight. This measures average performance throughout training; it is not a separate stability guarantee.', '',
        'Cohorts are pooled with one score per trial. Exact ties share a rank; IDs only order tied rows. Repeated hyperparameter settings remain separate trials and are not pooled into extra replicates. Select a configuration per algorithm, not an individual seed.', '']
    for group, count in result['counts'].items():
        lines.append(f"- {group}: {count['eligible']} eligible / {count['observed']} observed")
    for method in sorted({g.split('/')[0] for g in result['counts']}):
        rows = [c for c in result['configurations'] if c['method'] == method]
        ranked = sorted([c for c in rows if c['score'] is not None], key=lambda c: (-c['score'], c['run_id']))
        lines += ['', f'## {method}', '']
        if ranked:
            best = ranked[0]
            label = 'Winner' if result['ready_for_final_selection'] else 'Provisional leader'
            lines.append(f"{label}: {best['name']} ({best['run_id']}); score {best['score']:.6f}.")
        soft = [c for c in ranked if c['hyperparameters']['target_update_interval_or_tau'] <= 1]
        if soft:
            lines.append(f"Best soft-update candidate across both cohorts: {soft[0]['name']} ({soft[0]['run_id']}); score {soft[0]['score']:.6f}.")
        lines += ['', '| Rank | Display name / ID | Cohort | Score | Seed scores | Target |',
                  '|---:|---|---|---:|---|---|']
        rank, previous = 0, None
        for index, c in enumerate(ranked, 1):
            if c['score'] != previous:
                rank = index
            previous = c['score']
            tau = c['hyperparameters']['target_update_interval_or_tau']
            target = f"{'soft' if tau <= 1 else 'hard'} ({tau})"
            scores = ', '.join(f"{s['score']:.6f}" for s in c['seeds'])
            name = c['name'].replace('|', '\\|')
            lines.append(f"| {rank} | {name} / {c['run_id']} | {c['cohort']} | {c['score']:.6f} | {scores} | {target} |")
        lines += ['', 'Excluded trials:', '']
        lines += [f"- {c['name']} ({c['run_id']}): {c['excluded_reason']}" for c in rows if c['score'] is None] or ['- None.']
    return '\n'.join(lines).rstrip() + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=ROOT / 'configs/analysis/stage_gate_tuning_comparison.json')
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--local', action='store_true', help='Refresh from local/archived W&B logs without network access')
    parser.add_argument('--log-root', action='append', type=Path, help='Local search roots; repeatable; replaces default roots')
    parser.add_argument('--refresh', action='store_true', help='Download all six sweeps from W&B')
    args = parser.parse_args(argv)
    if args.local and args.refresh:
        parser.error('--local and --refresh are alternative collection modes')
    args.output = args.output or ROOT / ('results/tuning_comparison_local' if args.local else 'results/tuning_comparison')
    args.output.mkdir(parents=True, exist_ok=True)
    archive, manifest_path = args.output / 'curves.json.gz', args.output / 'manifest.json'
    if args.refresh or args.local:
        plan = json.loads(args.plan.read_text())
        ids = [cohorts.get(c) for cohorts in plan['algorithms'].values() for c in ('mixed', 'soft')]
        if not all(ids) or len(set(ids)) != len(ids):
            parser.error('Fill distinct mixed/soft sweep IDs for each algorithm in --plan')
        if args.local:
            from stage_gate_local_logs import collect_local
            roots = args.log_root or [ROOT / 'wandb', ROOT / 'results']
            snapshot = collect_local(plan, roots)
        else:
            import wandb
            snapshot = collect(wandb.Api(), plan)
        raw = gzip.compress(json.dumps(snapshot, sort_keys=True).encode(), mtime=0)
        archive.write_bytes(raw)
        manifest_path.write_text(json.dumps(dict(sha256=hashlib.sha256(raw).hexdigest(), plan=plan), indent=2) + '\n')
    else:
        if not archive.exists():
            parser.error('No snapshot: fill the sweep plan and use --refresh from an authenticated terminal')
        raw = archive.read_bytes()
        manifest = json.loads(manifest_path.read_text())
        if hashlib.sha256(raw).hexdigest() != manifest['sha256']:
            parser.error('Snapshot checksum mismatch')
        snapshot = json.loads(gzip.decompress(raw))
    result = compare(snapshot)
    result['curve_archive_sha256'] = hashlib.sha256(archive.read_bytes()).hexdigest()
    (args.output / 'scores.json').write_text(json.dumps(result, indent=2) + '\n')
    text = report(result)
    (args.output / 'ranking.md').write_text(text)
    print(text)
    print(f'Saved snapshot, manifest, scores and rankings in {args.output}')
    return 0 if result['ready_for_final_selection'] else 1


if __name__ == '__main__':
    sys.exit(main())
