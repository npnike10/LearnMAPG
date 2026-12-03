"""Display-name selection must preserve replicate identity and reject typos."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis'))
from plot_wandb import select_named_runs


def test_shared_name_selects_all_seeds_even_with_different_groups():
    records = [(None, f'run{i}', {}, 'method-task-hpt', f'group{i}') for i in range(5)]
    records.append((None, 'other', {}, 'other-name', 'group0'))
    assert len(select_named_runs(records, ['method-task-hpt'], [])) == 5
    assert len(select_named_runs(records, [], ['group0'])) == 2
    with pytest.raises(ValueError, match='No runs with display name'):
        select_named_runs(records, ['typo'], [])


def test_online_display_name_plot_scans_all_replicates(monkeypatch, tmp_path):
    import wandb
    from plot_wandb import main

    class Run:
        name = 'shared-display-name'
        group = 'test-group'
        def __init__(self, seed):
            self.id = f'seed{seed}'
            self.config = {'name': 'learnmaa2c_gt', 'env': 'gymma',
                           'env_args': {'key': 'StageGateMMDP-v0'}, 'seed': seed}
        def scan_history(self, keys):
            return iter([{'_step': 0, 'test_return_mean': 0},
                         {'_step': 100, 'test_return_mean': 10}])
    class API:
        def runs(self, project, filters):
            assert project == 'entity/project'
            assert filters == {'$or': [{'display_name': 'shared-display-name'}]}
            return [Run(1), Run(2)]
    monkeypatch.setattr(wandb, 'Api', API)
    assert main(['--source', 'wandb', '--project', 'entity/project',
                 '--run-name', 'shared-display-name', '--format', 'png',
                 '--output', str(tmp_path)]) == 0
    assert list(tmp_path.glob('*.png'))
