"""CPU StageGate fixed-policy diagnostic. Run with PYTHONPATH=src."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import one_hot
from utils.feature_gep import PredictiveFeatures, feature_basis, solve_restricted
from utils.neural_learnability import DeltaModel
from utils.dynamics_adapters.stage_gate_mmdp import StageGateMMDPDynamicsAdapter
from utils.reward_oracles.stage_gate_mmdp import StageGateMMDPRewardOracle
from utils.learnability_pbrs import LearnabilityPotentialSolver


def rollout(n, policy, rng, budget):
    rows = []
    while len(rows) < budget:
        s = 0
        for t in range(50):
            a = np.array([rng.choice(n, p=p) for p in policy[s]])
            following = s + int(a[s] == s)
            rows.append((s, a, following, t))
            s = following
            if s == n:
                break
    return tuple(np.stack(x) for x in zip(*rows))


def fit(model, data, states, n, steps, is_delta):
    s, a, following, _ = data
    valid = following < n
    s, a, following = (torch.as_tensor(x[valid]) for x in (s, a, following))
    opt = torch.optim.Adam(model.parameters(), lr=.001)
    for _ in range(steps):
        idx = torch.randint(len(s), (256,))
        actions = a[idx] if is_delta else one_hot(a[idx], n).flatten(1).float()
        err = model(states[s[idx]], actions) - (states[following[idx]] - states[s[idx]])
        opt.zero_grad()
        err.square().sum(1).mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
        opt.step()


@torch.no_grad()
def sampled(n, policy, data, states, enc, delta, basis, predicted):
    # Paired RNG for both successor evaluators and all encoder comparisons.
    rng = np.random.default_rng(905)
    s, _, _, times = data
    ids = rng.choice(len(s), min(128, len(s)), replace=False)
    stages = s[ids]
    weights = len(s)*.01*.99**times[ids] / ((times == 0).sum()*len(ids))
    draws = np.stack([[rng.choice(n, (2, 2), p=p) for p in policy[j]] for j in stages])
    features = enc(states[:n]).double().numpy()
    to_basis = np.linalg.pinv(features, rcond=max(features.shape)*np.finfo(float).eps) @ basis[:-1,:-1]
    matrices = []
    for i in range(n):
        actions = np.broadcast_to(draws.transpose(0,2,3,1)[:,:,:,None,:],
                                  (len(ids),2,2,n,n)).copy()
        actions[...,i] = np.arange(n)
        flat = actions.reshape(-1,n)
        current = np.repeat(stages, 4*n)
        following = current + (flat[np.arange(len(flat)),current] == current)
        done = following == n
        if predicted:
            coords = []
            for rows in np.array_split(np.arange(len(flat)), max(1,len(flat)//1024)):
                sn = delta.predict_next_state(states[current[rows]], torch.tensor(flat[rows]))[:,0]
                coords.append(enc(sn).double().numpy() @ to_basis)
            z = np.concatenate(coords)
        else:
            z = basis[np.minimum(following,n-1),:-1]
        v = np.column_stack((.99*z*(~done[:,None]), n*done)).reshape(len(ids),2,2,n,-1)
        p = policy[stages,i][:,None,None,:,None]
        c = v - (p*v).sum(3,keepdims=True)
        c *= np.sqrt(weights[:,None,None,None,None]*p/2)
        diff = (v[:,:,0]-v[:,:,1])*np.sqrt(weights[:,None,None,None]*p[:,:,0]/2)
        c, diff = c.reshape(-1,c.shape[-1]), diff.reshape(-1,diff.shape[-1])
        matrices.append((c.T@c,diff.T@diff))
    return matrices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1515895235)
    parser.add_argument('--steps', type=int, default=500)
    args = parser.parse_args()
    torch.set_num_threads(1)
    n = 13
    cfg = SimpleNamespace(n_agents=n,n_actions=n,env='gymma',env_args={'key':'StageGateMMDP-v0'},reward_scalarisation='sum')
    adapter = StageGateMMDPDynamicsAdapter(cfg)
    solver = LearnabilityPotentialSolver(adapter,StageGateMMDPRewardOracle(cfg),.99)
    states = torch.tensor(adapter.get_policy_inputs()['state'])
    records = []
    for train_name, advance in [('uniform',1/n),('progress',.5)]:
        policy = np.full((n,n,n),1/n)
        for s in range(n):
            policy[s,s] = (1-advance)/(n-1)
            policy[s,s,s] = advance
        train = rollout(n, policy, np.random.default_rng(args.seed), 10000)
        train = tuple(x[:10000] for x in train)
        torch.manual_seed(args.seed)
        delta = DeltaModel(states.shape[1],n,n)
        fit(delta,train,states,n,args.steps,True)
        for width in (13,12,8):
            torch.manual_seed(args.seed)
            model = PredictiveFeatures(states.shape[1],n*n,width)
            for kind in ('random','learned'):
                if kind == 'learned':
                    fit(model,train,states,n,args.steps,False)
                basis = feature_basis(model.encoder(states[:n]).detach().numpy())
                for evaluation in ('uniform','progress'):
                    pi = np.full_like(policy,1/n)
                    if evaluation == 'progress':
                        for s in range(n):
                            pi[s,s] = .5/(n-1)
                            pi[s,s,s] = .5
                    held = rollout(n,pi,np.random.default_rng(args.seed+1),500)
                    hs, ha, hf, _ = held
                    with torch.no_grad():
                        err = (model(states[hs],one_hot(torch.tensor(ha),n).flatten(1).float()) - (states[hf]-states[hs])).square().sum(1).numpy()
                    ref = solver.solve(pi)
                    matrices = ref.matrices
                    exact = [(basis.T@a@basis,basis.T@b@basis) for a,b in zip(matrices.numerator,matrices.denominator)]
                    for mode in ('exact','sample_true','sample_delta'):
                        pairs = exact if mode=='exact' else sampled(n,pi,held,states,model.encoder,delta,basis,mode=='sample_delta')
                        agents = []
                        for i,(a,b) in enumerate(pairs):
                            x,status = solve_restricted(a,b,basis)
                            signal = x@matrices.numerator[i]@x
                            noise = x@matrices.denominator[i]@x
                            ratio = signal/(noise+solver.gep_eps*(x@x))
                            agents.append(dict(signal=signal,noise=noise,ratio=ratio,retention=ratio/ref.eigenvalues[i],status=status))
                        def error(mask):
                            return float(err[mask].mean()) if mask.any() else None
                        records.append(dict(train=train_name,evaluation=evaluation,width=width,kind=kind,mode=mode,rank=basis.shape[1]-1,visits=np.bincount(train[0],minlength=n).tolist(),advance_error=error((hf!=hs)&(hf<n)),stall_error=error(hf==hs),agents=agents))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(seed=args.seed,steps=args.steps,records=records),allow_nan=False))

if __name__ == '__main__':
    main()
