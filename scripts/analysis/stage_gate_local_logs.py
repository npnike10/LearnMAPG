"""Read local W&B streams for the combined tuning comparison, without API calls."""
import json
from pathlib import Path
import sys

import yaml
from wandb.proto import wandb_internal_pb2
from wandb.sdk.internal import datastore


def decode(items):
    return {(i.key or '.'.join(i.nested_key)): json.loads(i.value_json) for i in items}


def read_local(path, header_only=False):
    store = datastore.DataStore()
    store.open_for_scan(str(path))
    result = dict(state='incomplete', config={}, history=[], source=str(path))
    try:
        while (data := store.scan_data()) is not None:
            record = wandb_internal_pb2.Record()
            record.ParseFromString(data)
            kind = record.WhichOneof('record_type')
            if kind == 'run':
                run = record.run
                result.update(run_id=run.run_id, name=run.display_name, entity=run.entity,
                              project=run.project, sweep_id=run.sweep_id)
                result['config'].update(decode(run.config.update))
                if header_only:
                    return result
            elif kind == 'config':
                result['config'].update(decode(record.config.update))
            elif kind == 'history':
                row = decode(record.history.item)
                if 'test_return_mean' in row and '_step' in row:
                    result['history'].append([row['_step'], row['test_return_mean']])
            elif kind == 'exit':
                result['state'] = 'finished' if record.exit.exit_code == 0 else 'failed'
    finally:
        store.close()
    if 'run_id' not in result:
        raise ValueError('no run record')
    config_file = path.parent / 'files/config.yaml'
    if config_file.exists():
        raw = yaml.safe_load(config_file.read_text()) or {}
        result['config'].update({k: v['value'] for k, v in raw.items()
                                if isinstance(v, dict) and 'value' in v})
    result['config'].pop('_wandb', None)
    return result


def collect_local(plan, roots):
    selected = {sid: (method, cohort) for method, cohorts in plan['algorithms'].items()
                for cohort, sid in cohorts.items()}
    index, summary_ids, warnings = {}, set(), []
    for path in sorted({p for root in roots if root.exists() for p in root.rglob('run-*.wandb')}):
        try:
            header = read_local(path, header_only=True)
            if (header['entity'], header['project']) != (plan['entity'], plan['project']):
                continue
            index.setdefault(header['run_id'], []).append(path)
            if header['sweep_id'] in selected:
                summary_ids.add(header['run_id'])
        except Exception as exc:
            warnings.append(f'{path}: {exc}')
    def load(rid):
        best = None
        errors = []
        for path in index.get(rid, []):
            try:
                data = read_local(path)
                if data['state'] == 'finished':
                    return data
                if best is None:
                    best = data
            except Exception as exc:
                errors.append(str(exc))
        if best is not None:
            return best
        raise ValueError('; '.join(errors) or 'local file missing')
    trials, children = [], {}
    for rid in sorted(summary_ids):
        try:
            run = load(rid)
        except Exception as exc:
            warnings.append(f'Summary {rid} unreadable: {exc}')
            continue
        method, cohort = selected[run['sweep_id']]
        cfg = run['config']
        trial = {k: run[k] for k in ('run_id', 'name', 'state', 'entity', 'project', 'sweep_id', 'config', 'source')}
        trial.update(method=method, cohort=cohort, original_metric=None,
                     original_metric_note='not queried; all scores recomputed from local history', seed_errors={})
        trials.append(trial)
        for child_id in cfg.get('seed_run_ids', []) or []:
            if child_id in children:
                continue
            try:
                children[child_id] = load(child_id)
            except Exception as exc:
                trial['seed_errors'][child_id] = str(exc)
        print(f"Read locally {method}/{cohort}: {run['name']} ({rid})", file=sys.stderr)
    for warning in warnings:
        print(f'Warning: {warning}', file=sys.stderr)
    return dict(plan=plan, trials=trials, children=children, source='local',
                search_roots=[str(r) for r in roots], collection_warnings=warnings)
