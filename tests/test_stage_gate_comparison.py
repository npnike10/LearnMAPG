import gzip
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis'))
from compare_stage_gate_sweeps import METHODS, collect, compare, main, report, score_trial
from stage_gate_tuning_metric import CHECKPOINTS


def snapshot():
    plan = dict(entity='e', project='p', n_agents=10, time_limit=50, test_nepisode=50,
                test_greedy=True, expected_trials_per_cohort=1, expected_seeds_per_trial=3,
                algorithms={m: dict(mixed=m+'mixed', soft=m+'soft') for m in METHODS})
    trials, children = [], {}
    for method, learner in METHODS.items():
        for cohort in ('mixed', 'soft'):
            rid = method + cohort
            ids = [rid + str(i) for i in range(3)]
            trials.append(dict(run_id=rid, name='display-'+rid, state='finished', entity='e',
                project='p', method=method, cohort=cohort, sweep_id=rid,
                original_metric='steps_to_target' if cohort == 'mixed' else 'stage_gate_mean_eval_return',
                config=dict(seed_run_ids=ids, seeds=[1, 2, 3], num_seeds=3)))
            for i, child in enumerate(ids):
                config = dict(seed=i+1, env='gymma', env_args=dict(key='StageGateMMDP-v0', n_agents=10, time_limit=50),
                    learner=learner, t_max=1500000, common_reward=True, reward_scalarisation='sum',
                    test_greedy=True, test_nepisode=50, target_update_interval_or_tau=.01 if cohort == 'soft' else 200)
                children[child] = dict(state='finished', config=config,
                    history=[[x, i+1 if cohort == 'mixed' else i+2] for x in CHECKPOINTS])
    return dict(plan=plan, trials=trials, children=children)


def test_combines_both_metrics_and_infers_soft_from_child_config():
    result = compare(snapshot())
    assert result['ready_for_final_selection']
    for c in result['configurations']:
        assert c['score'] == (2 if c['cohort'] == 'mixed' else 3)
    assert 'display-drmaa2c_gtsoft' in report(result)


def test_missing_seed_and_mixed_configuration_are_excluded():
    data = snapshot()
    trial = data['trials'][0]
    ids = trial['config']['seed_run_ids']
    del data['children'][ids[-1]]
    c = score_trial(trial, data['children'], data['plan'])
    assert c['score'] is None and 'missing seed' in c['excluded_reason']
    data = snapshot()
    trial = data['trials'][0]
    data['children'][trial['config']['seed_run_ids'][0]]['config']['use_rnn'] = True
    c = score_trial(trial, data['children'], data['plan'])
    assert c['score'] is None and 'configuration' in c['excluded_reason']


def test_counts_and_failed_states_prevent_final_selection():
    data = snapshot()
    data['plan']['expected_trials_per_cohort'] = 30
    assert not compare(data)['ready_for_final_selection']
    data = snapshot()
    data['trials'][0]['state'] = 'running'
    result = compare(data)
    assert not result['ready_for_final_selection']
    assert result['configurations'][0]['score'] is None


def test_full_curve_drops_affect_ranking_despite_early_maximum():
    data = snapshot()
    trial = data['trials'][0]
    for rid in trial['config']['seed_run_ids']:
        data['children'][rid]['history'] = [[x, 10 if x < 100000 else 0] for x in CHECKPOINTS]
    c = score_trial(trial, data['children'], data['plan'])
    assert c['score'] < 1


def test_offline_reproduction_and_checksum(tmp_path):
    data = snapshot()
    raw = gzip.compress(json.dumps(data).encode(), mtime=0)
    (tmp_path/'curves.json.gz').write_bytes(raw)
    (tmp_path/'manifest.json').write_text(json.dumps(dict(sha256=hashlib.sha256(raw).hexdigest())))
    assert main(['--output', str(tmp_path)]) == 0
    before = (tmp_path/'scores.json').read_bytes()
    assert main(['--output', str(tmp_path)]) == 0
    assert (tmp_path/'scores.json').read_bytes() == before
    (tmp_path/'curves.json.gz').write_bytes(raw+b'corruption')
    with pytest.raises(SystemExit):
        main(['--output', str(tmp_path)])


def test_read_only_collection_uses_full_scan_history():
    data = snapshot()
    class Child:
        name, state = 'child', 'finished'
        def __init__(self, rid):
            self.config = data['children'][rid]['config']
            self.rows = data['children'][rid]['history']
        def scan_history(self, keys):
            return ({'_step': x, 'test_return_mean': y} for x, y in self.rows)
    class Run:
        state = 'finished'
        def __init__(self, trial):
            self.id, self.name, self.config = trial['run_id'], trial['name'], trial['config']
    class Sweep:
        config = {'metric': {'name': 'steps_to_target', 'goal': 'minimize'}}
        def __init__(self, rid):
            self.runs = [Run(t) for t in data['trials'] if t['sweep_id'] == rid]
    class API:
        def sweep(self, path):
            return Sweep(path.split('/')[-1])
        def run(self, path):
            return Child(path.split('/')[-1])
    result = compare(collect(API(), data['plan']))
    assert result['ready_for_final_selection']
    assert len(result['configurations']) == 6


def test_inconsistent_seed_configs_are_excluded():
    data = snapshot()
    trial = data['trials'][0]
    children = data['children']
    for rid in trial['config']['seed_run_ids']:
        children[rid]['config']['use_rnn'] = True
    assert score_trial(trial, children, data['plan'])['score'] is not None
    children[trial['config']['seed_run_ids'][0]]['config']['use_rnn'] = False
    result = score_trial(trial, children, data['plan'])
    assert result['score'] is None
    assert 'configuration' in result['excluded_reason']


def test_local_stream_reads_final_seed_mapping_and_exit_status(tmp_path):
    from stage_gate_local_logs import read_local, collect_local
    from wandb.proto import wandb_internal_pb2 as pb
    from wandb.sdk.internal.datastore import DataStore

    def write(rid, sweep='', config=None, update=None, exit_code=0):
        directory = tmp_path / ('run-' + rid)
        directory.mkdir()
        path = directory / ('run-' + rid + '.wandb')
        store = DataStore()
        store.open_for_write(str(path))
        r = pb.Record()
        r.run.run_id, r.run.display_name = rid, 'display-' + rid
        r.run.entity, r.run.project, r.run.sweep_id = 'e', 'p', sweep
        for key, value in (config or {}).items():
            item = r.run.config.update.add(); item.key = key; item.value_json = json.dumps(value)
        store.write(r)
        if update:
            r = pb.Record()
            for key, value in update.items():
                item = r.config.update.add(); item.key = key; item.value_json = json.dumps(value)
            store.write(r)
        r = pb.Record()
        for key, value in {'_step': 10000, 'test_return_mean': 7}.items():
            item = r.history.item.add(); item.nested_key.append(key); item.value_json = json.dumps(value)
        store.write(r)
        if exit_code is not None:
            r = pb.Record(); r.exit.exit_code = exit_code; store.write(r)
        store.close()
        return path

    summary = write('summary', 'mixed-id', update={'seed_run_ids': ['child']})
    write('child', config={'seed': 1})
    failed = write('failed', exit_code=1)
    unfinished = write('unfinished', exit_code=None)
    assert read_local(summary)['config']['seed_run_ids'] == ['child']
    assert read_local(failed)['state'] == 'failed'
    assert read_local(unfinished)['state'] == 'incomplete'
    plan = dict(entity='e', project='p', algorithms={'maa2c': {'mixed': 'mixed-id', 'soft': 'soft-id'}})
    result = collect_local(plan, [tmp_path])
    assert len(result['trials']) == 1
    assert result['children']['child']['history'] == [[10000, 7]]
    assert result['children']['child']['state'] == 'finished'
