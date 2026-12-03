from types import SimpleNamespace
import pytest
import torch as th
from utils.reward_oracles import build_reward_oracle
from utils.neural_reward_oracles import ContextRewardOracle
from learners.drmaa2c_gt_learner import DRMAA2CGTLearner


@pytest.mark.parametrize("kind", ["rware", "lbf"])
def test_factory_requires_context(kind):
    with pytest.raises(ValueError, match='matching'):
        build_reward_oracle(kind, SimpleNamespace())
    assert isinstance(build_reward_oracle(kind, SimpleNamespace(
        reward_oracle_spec={'kind': kind}, reward_scalarisation='sum')), ContextRewardOracle)


@pytest.mark.parametrize("kind", ["rware", "lbf"])
def test_context_alignment_and_padding(kind):
    learner = object.__new__(DRMAA2CGTLearner)
    learner.args = SimpleNamespace(ground_truth_reward_oracle=kind)
    learner.n_agents, learner.n_actions = 4, 5
    class Oracle:
        def evaluate(self, states, actions, context):
            assert len(states) == 40
            assert (context[:, 0] > 0).all()
            return context[:, 0] + actions.float().sum(-1)
    learner.reward_oracle = Oracle()
    batch = {'state': th.zeros(1, 4, 2),
             'filled': th.tensor([[[1], [1], [1], [0]]]),
             'terminated': th.tensor([[[0], [1], [0], [0]]]),
             'reward_oracle_context': th.tensor([[[10.], [20.], [0.], [0.]]])}
    rewards = learner._counterfactual_rewards(batch, th.zeros(1, 3, 4, 1, dtype=th.long))
    th.testing.assert_close(rewards[0, 0], (10 + th.arange(5.)).expand(4, -1))
    th.testing.assert_close(rewards[0, 1], (20 + th.arange(5.)).expand(4, -1))
    assert not rewards[0, 2].any()


def test_lbf_campaign_config_parity():
    from pathlib import Path
    import yaml
    root = Path(__file__).resolve().parents[1] / 'src/config/algs'
    names = ('maa2c_lbf', 'drmaa2c_gt_lbf', 'learnmaa2c_neural_gt_lbf')
    expected = dict(lr=0.0007, hidden_dim=64, entropy_coef=0.01,
                    target_update_interval_or_tau=0.01, q_nstep=5, t_max=20050000)
    for name in names:
        config = yaml.safe_load((root / (name + '.yaml')).read_text())
        assert {key: config[key] for key in expected} == expected
