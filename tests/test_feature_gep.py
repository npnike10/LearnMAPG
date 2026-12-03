from types import SimpleNamespace
import numpy as np
import pytest
from utils.feature_gep import feature_basis, solve_restricted
from utils.learnability_pbrs import LearnabilityPotentialSolver
from utils.dynamics_adapters.stage_gate_mmdp import StageGateMMDPDynamicsAdapter
from utils.reward_oracles.stage_gate_mmdp import StageGateMMDPRewardOracle


@pytest.mark.parametrize('n',[10,13])
def test_basis_parity(n):
    args = SimpleNamespace(n_agents=n,n_actions=n,env='gymma',env_args={'key':'StageGateMMDP-v0'},reward_scalarisation='sum')
    solver = LearnabilityPotentialSolver(StageGateMMDPDynamicsAdapter(args),StageGateMMDPRewardOracle(args),.99)
    ref = solver.solve(np.full((n,n,n),1/n))
    eye = np.eye(n)
    for features in [eye,np.random.default_rng(42).normal(size=(n,n)),np.column_stack((eye,eye))]:
        basis = feature_basis(features)
        for i,(a,b) in enumerate(zip(ref.matrices.numerator,ref.matrices.denominator)):
            x,status = solve_restricted(basis.T@a@basis,basis.T@b@basis,basis)
            assert status == ref.diagnostics[i]['status']
            np.testing.assert_allclose(x[:-1],ref.phi[i,:n],atol=1e-6,rtol=1e-7)
    basis = feature_basis(eye*0)
    x,status = solve_restricted(np.zeros((1,1)),np.zeros((1,1)),basis)
    assert status == 'zero_signal'
    np.testing.assert_array_equal(x,np.r_[np.zeros(n),1])


def test_paired_sampled_successors_match_for_perfect_predictor():
    import importlib.util
    from pathlib import Path
    import torch
    from torch.nn.functional import one_hot
    path = Path(__file__).resolve().parents[1] / 'scripts/analysis/feature_gep.py'
    spec = importlib.util.spec_from_file_location('diagnostic', path)
    diagnostic = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diagnostic)
    n = 3
    states = torch.eye(n+1)
    pi = np.full((n,n,n),1/n)
    data = diagnostic.rollout(n,pi,np.random.default_rng(33),100)
    basis = feature_basis(states[:n,:n].numpy())
    class PerfectModel:
        def predict_next_state(self, state, action):
            stage = state.argmax(-1)
            following = stage + (action.gather(1,stage[:,None]).flatten()==stage)
            return one_hot(following,n+1).float()[:,None]
    args = (n,pi,data,states,lambda s:s[:,:n],PerfectModel(),basis)
    exact = diagnostic.sampled(*args,False)
    model = diagnostic.sampled(*args,True)
    np.testing.assert_allclose(exact,model,atol=1e-13)
    # An inactive agent cannot affect the signal on a batch drawn only at gate 0.
    first = tuple(x[data[0]==0] for x in data)
    pairs = diagnostic.sampled(n,pi,first,*args[3:],False)
    assert np.linalg.norm(pairs[0][0]) > 0
    np.testing.assert_allclose(pairs[1][0],0,atol=1e-13)


def test_sampled_gram_matches_scalar_action_moments():
    import torch
    from utils.feature_gep import contrast_rows
    from utils.neural_learnability import action_moments
    rng = torch.Generator().manual_seed(42)
    for probabilities in ([.2,0.,.8],[1.]):
        p = torch.tensor(probabilities,dtype=torch.float64)
        v = torch.randn(3,2,len(p),6,generator=rng,dtype=p.dtype)
        x = torch.randn(6,generator=rng,dtype=p.dtype)
        w = torch.tensor(.07,dtype=p.dtype)
        left,right = contrast_rows(v,p,w)
        s,n = action_moments(v@x,p)
        torch.testing.assert_close(x@(left.T@left)@x,w*s)
        torch.testing.assert_close(x@(right.T@right)@x,w*n)


def test_terminal_and_truncated_feature_shaping(monkeypatch):
    import torch
    from test_neural_learnability import learner_and_batch
    from learners.actor_critic_learner import ActorCriticLearner
    learner,batch = learner_and_batch(architecture='raw_state')
    # Same trajectory, except the second episode ends at a collection cutoff.
    batch['terminated'][1,2,0] = 0
    with torch.no_grad():
        learner.potential.coefficients.copy_(
            torch.arange(learner.potential.coefficients.numel()).reshape_as(learner.potential.coefficients))
        phi = learner.potential.all_agents(batch['state'])
    monkeypatch.setattr(learner,'_update_potential',lambda *args:None)
    observed = []
    monkeypatch.setattr(ActorCriticLearner,'train',lambda self,shaped,*args:observed.append(shaped['reward']))
    learner.train(batch,6,0)
    for episode in (0,1):
        expected = batch['reward'][episode,2] - phi[episode,2]
        if episode == 1:
            expected = expected + learner.args.gamma * phi[episode,3]
        torch.testing.assert_close(observed[0][episode,2], expected)


@pytest.mark.parametrize('cap',[.1,1.,10.])
def test_rms_solver_matches_scalar_search(cap):
    from utils.feature_gep import solve_rms_limited
    a = np.outer([2.,1.],[2.,1.])
    b = np.eye(2)
    x,status = solve_rms_limited(a,b,np.ones((1,1)),cap,1e-6,1e-10)
    assert status == 'accepted'
    # Unconstrained optimum is w=2, constraint is |w| <= cap.
    np.testing.assert_allclose(x,[min(2.,cap),1.],atol=1e-7)


@pytest.mark.parametrize('rewarded,budget', [(2,128),(499,128),(0,128),(500,128),(3,1),(10,500)])
def test_stratified_inclusion_weights(rewarded,budget):
    import torch
    from utils.feature_gep import stratified_timesteps
    ids = torch.arange(500)
    selected,weights = stratified_timesteps(ids,ids<rewarded,budget)
    assert len(selected.unique()) == budget
    if budget != 1:
        assert weights[selected<rewarded].sum().item() == pytest.approx(rewarded)
        assert weights[selected>=rewarded].sum().item() == pytest.approx(500-rewarded)
    assert weights.sum().item() == pytest.approx(500)
