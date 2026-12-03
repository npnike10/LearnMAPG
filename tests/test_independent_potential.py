"""Independent-potential reference, isolation and compatibility checks (CPU)."""
import copy
import pytest
import torch as th
from torch import nn
from utils.neural_learnability import Potential, IndependentPotential, build_potential, action_moments
from test_neural_learnability import learner_and_batch


def references(model):
    nets = []
    for i in range(model.agents):
        net = nn.Sequential(nn.Linear(model.weights[0].shape[-1], model.weights[0].shape[1]), nn.ReLU(),
                            nn.Linear(model.weights[1].shape[-1], model.weights[1].shape[1]), nn.ReLU(),
                            nn.Linear(model.weights[2].shape[-1], 1)).double()
        with th.no_grad():
            for layer, j in enumerate((0, 2, 4)):
                net[j].weight.copy_(model.weights[layer][i])
                net[j].bias.copy_(model.biases[layer][i])
        nets.append(net)
    return nets


def assert_parameters(model, nets, gradients=False):
    for i, net in enumerate(nets):
        for layer, j in enumerate((0, 2, 4)):
            for actual, expected in ((model.weights[layer], net[j].weight), (model.biases[layer], net[j].bias)):
                a, b = (actual.grad[i], expected.grad) if gradients else (actual[i], expected)
                th.testing.assert_close(a, b, atol=1e-10, rtol=1e-7)


def test_shared_factory_rng():
    th.manual_seed(4)
    original = Potential(7, 3)
    rng = th.get_rng_state()
    for kwargs in ({}, {'architecture': 'shared'}):
        th.manual_seed(4)
        new = build_potential(7, 3, 300., 128, **kwargs)
        assert th.equal(rng, th.get_rng_state())
        for a, b in zip(original.parameters(), new.parameters()):
            assert th.equal(a, b)


def test_batched_reference_moments_clipping_adam():
    th.manual_seed(12)
    model = IndependentPotential(7, 3, hidden=8).double()
    nets = references(model)
    optimizer = th.optim.Adam(model.parameters(), lr=.0003)
    reference_optimizer = th.optim.Adam([p for net in nets for p in net.parameters()], lr=.0003)
    for _ in range(2):
        optimizer.zero_grad(); reference_optimizer.zero_grad()
        states = th.randn(56, 7, dtype=th.double)
        ids = th.tensor([0]*32 + [1]*16 + [2]*8)
        order = th.randperm(len(ids)); states, ids = states[order], ids[order]
        actual = model(states, ids)
        expected = th.zeros_like(actual)
        for i, net in enumerate(nets):
            rows = (ids == i).nonzero().flatten()
            expected = expected.index_copy(0, rows, 300*th.tanh(net(states[rows]).squeeze(-1)/300))
        th.testing.assert_close(actual, expected)
        losses = []
        for values in (actual, expected):
            ratios = []
            for i, actions in enumerate((4, 2, 1)):
                v = values[ids == i].reshape(4, 2, actions)
                probabilities = th.arange(1, actions+1, dtype=th.double); probabilities /= probabilities.sum()
                signal, noise = action_moments(v, probabilities)
                ratios.append(signal/(noise+1e-6))
            losses.append(-th.stack(ratios).mean())
        th.testing.assert_close(*losses)
        losses[0].backward(); losses[1].backward()
        assert_parameters(model, nets, True)
        norms = model.clip_grad_norm_()
        for i, net in enumerate(nets):
            th.testing.assert_close(norms[i], nn.utils.clip_grad_norm_(net.parameters(),10.))
        assert_parameters(model, nets, True)
        optimizer.step(); reference_optimizer.step()
        assert_parameters(model, nets)
    states = th.randn(2, 4, 7, dtype=th.double)
    expected = th.stack([300*th.tanh(net(states).squeeze(-1)/300) for net in nets], -1)
    th.testing.assert_close(model.all_agents(states), expected)
    th.testing.assert_close(model(states[:,:,None,:].expand(-1,-1,3,-1), th.arange(3)), expected)


def test_isolation_and_independent_clipping():
    model = IndependentPotential(4, 3, hidden=8)
    before = copy.deepcopy(model.state_dict())
    optimizer = th.optim.Adam(model.parameters())
    model(th.randn(9,4), th.ones(9,dtype=th.long)).sum().backward()
    for p in model.parameters():
        assert th.count_nonzero(p.grad[[0,2]]) == 0
    model.clip_grad_norm_(); optimizer.step()
    for name, p in model.state_dict().items():
        assert th.equal(p[[0,2]], before[name][[0,2]])
    for p in model.parameters():
        p.grad = th.ones_like(p)
    control = copy.deepcopy(model)
    for p, q in zip(model.parameters(),control.parameters()):
        q.grad = p.grad.clone()
        p.grad[0] *= 1e8
    model.clip_grad_norm_(); control.clip_grad_norm_()
    for p,q in zip(model.parameters(),control.parameters()):
        th.testing.assert_close(p.grad[1:],q.grad[1:])


@pytest.mark.parametrize('exact,use_rnn', [(True,False),(False,False),(False,True)])
def test_training_restore_and_mismatch(tmp_path, exact, use_rnn):
    learner,batch = learner_and_batch(exact,use_rnn, architecture='independent')
    learner.train(batch,6,0)
    learner.save_models(tmp_path)
    restored,_ = learner_and_batch(exact,use_rnn, architecture='independent')
    restored.load_models(tmp_path)
    rng=th.get_rng_state()
    learner.train(batch,12,2)
    th.set_rng_state(rng); restored.train(batch,12,2)
    for p,q in zip(learner.potential.parameters(),restored.potential.parameters()):
        th.testing.assert_close(p,q)
    shared,_=learner_and_batch(exact,use_rnn)
    with pytest.raises(ValueError,match='architecture mismatch'):
        shared.load_models(tmp_path)


def test_legacy_shared_checkpoint(tmp_path):
    learner,_=learner_and_batch()
    learner.save_models(tmp_path)
    saved=th.load(tmp_path/'neural_gt.th',weights_only=True)
    del saved['potential_architecture']
    th.save(saved,tmp_path/'neural_gt.th')
    restored,_=learner_and_batch()
    restored.load_models(tmp_path)
    for p,q in zip(learner.potential.parameters(),restored.potential.parameters()):
        assert th.equal(p,q)


def test_ragged_queries_and_empty():
    model=IndependentPotential(7,4,hidden=8).double()
    nets=references(model)
    ids=th.tensor([3,0,3,1,3,0,3,3,1,3,3])
    states=th.randn(len(ids),7,dtype=th.double)
    expected=th.stack([300*th.tanh(nets[int(i)](s).squeeze()/300) for s,i in zip(states,ids)])
    th.testing.assert_close(model(states,ids),expected)
    assert model(states[:0],ids[:0]).shape == (0,)


def test_omitted_shared_training(monkeypatch):
    from learners.learnmaa2c_neural_gt_learner import LearnMAA2CNeuralGTLearner
    original=LearnMAA2CNeuralGTLearner.__init__
    th.manual_seed(123)
    explicit,batch=learner_and_batch()
    initial_rng=th.get_rng_state()
    def without_option(self,mac,scheme,logger,args):
        del args.potential_architecture
        original(self,mac,scheme,logger,args)
    monkeypatch.setattr(LearnMAA2CNeuralGTLearner,'__init__',without_option)
    th.manual_seed(123)
    omitted,_=learner_and_batch()
    assert th.equal(initial_rng,th.get_rng_state())
    explicit.train(batch,6,0)
    final_rng=th.get_rng_state()
    th.set_rng_state(initial_rng); omitted.train(batch,6,0)
    assert th.equal(final_rng,th.get_rng_state())
    for p,q in zip(explicit.potential.parameters(),omitted.potential.parameters()):
        assert th.equal(p,q)
