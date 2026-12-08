from types import SimpleNamespace

import torch

from learners.marginal_mappo_learned import PositiveRewardReplay


def test_only_reward_fit_replays_prior_positive_events(tmp_path):
    replay = PositiveRewardReplay(13)
    s = torch.tensor([[1.], [2.], [3.]])
    a = torch.tensor([[1], [0], [2]])
    raw = torch.tensor([0., 1., -1.])
    stats = SimpleNamespace(mean=torch.tensor([2.]), var=torch.tensor([4.]))
    y = (raw - 2) / 2
    for i in range(2):
        fs, fa, fy = replay.fit_batch(s, a, raw, y, stats)
        assert fs[0].item() == (1 if i == 0 else 2)
        assert fy[0].item() == (-1 if i == 0 else -.5)
        assert fa[0].item() == (1 if i == 0 else 0)
        torch.testing.assert_close(fy[1:], y[1:])
    assert len(replay.samples) == 2 and len(replay.distinct) == 1 and replay.draws == 1
    assert s[0].item() == 1 and y[0].item() == -1 and a[0].item() == 1
    replay.fit_batch(s, a, torch.ones(3), y, stats)
    assert replay.draws == 1 and len(replay.samples) == 5
    path = tmp_path/'positive_replay.th'
    replay.save(path)
    restored = PositiveRewardReplay(42)
    restored.load(path)
    assert restored.distinct == replay.distinct and restored.draws == 1
    stats.mean.fill_(5.)
    zero = torch.zeros(3)
    new_y = (zero-5.)/2
    for _ in range(10):
        expected = replay.fit_batch(s, a, zero, new_y, stats)
        actual = restored.fit_batch(s, a, zero, new_y, stats)
        for x, z in zip(actual, expected):
            torch.testing.assert_close(x, z)
        assert (actual[2] == -2.).sum() == 1
