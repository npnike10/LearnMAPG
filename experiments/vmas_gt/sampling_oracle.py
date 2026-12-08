"""Exact expectations for the ordered, first-visitor reward in native VMAS Sampling."""
from dataclasses import dataclass

import torch

from oracle import isolated_simulator_rng, tensor_fork
from target_oracle import TargetRewardRunner


@dataclass
class SamplingFactors:
    cells: torch.Tensor
    values: torch.Tensor
    n_cells: int

    def rows(self,indices):
        return SamplingFactors(self.cells[indices],self.values[indices],self.n_cells)

    def realized(self,actions):
        cells=self.cells.gather(2,actions[:,:,None]).squeeze(2)
        values=self.values.gather(2,actions[:,:,None]).squeeze(2)
        earlier=(cells[:,:,None]==cells[:,None,:]).tril(-1).any(2)
        return (values*(~earlier)).sum(1)


@torch.no_grad()
def conditional_sampling(factors,actions,probabilities,method):
    """Sum each agent's value times the probability it is first in its cell."""
    p=probabilities.detach().double();p=p/p.sum(-1,keepdim=True)
    lanes,n,na=p.shape
    fixed=torch.nn.functional.one_hot(actions,num_classes=na).to(p.dtype)
    focal=torch.eye(n,dtype=torch.bool)[None,:,:,None]
    if method=='marginal':
        q=torch.where(focal,fixed[:,None],p[:,None])
    elif method=='difference':
        q=torch.where(focal,p[:,None],fixed[:,None])
    else:raise ValueError(method)
    # Axis 1 indexes the focal policy, axis 2 the native order of sampling agents.
    cells=factors.cells[:,None].expand(-1,n,-1,-1)
    cell_prob=p.new_zeros((lanes,n,n,factors.n_cells)).scatter_add_(3,cells,q)
    miss=(1-cell_prob).clamp(0,1)
    before=torch.cat((torch.ones_like(miss[:,:,:1]),miss.cumprod(2)[:,:,:-1]),2)
    first=before.gather(3,cells)
    expectation=(q*factors.values[:,None]*first).sum((-1,-2))
    real=factors.realized(actions)
    reward=expectation if method=='marginal' else real[:,None].double()-expectation
    return reward.float(),real.float()


class NativeSamplingOracle:
    """Read native next positions and Gaussian values from independent copies of one step."""
    def __init__(self,env,schema,task):
        self.env,self.schema=env,schema
        scenario=env.scenario
        if (task['scenario']!='sampling' or
            not scenario.shared_rew or env.world._substeps!=1 or env.world.joints or
            any(a.action_script is not None for a in env.agents)):
            raise ValueError('This expectation requires native shared Sampling with one physics substep.')
        self.n_actions=env.action_space[0].n
        assert all(sp.n==self.n_actions for sp in env.action_space)

    @torch.no_grad()
    def factors(self):
        env=self.env;size=self.n_actions;lanes=env.num_envs
        with isolated_simulator_rng():
            fork=tensor_fork(env,self.schema,size)
            labels=torch.arange(size).repeat(lanes)
            # In one native substep all contact forces use pre-action positions.
            # Other agents' current actions enter their own integration only.
            fork.step([labels.clone() for _ in env.agents])
            s=fork.scenario
            s.sampled=env.scenario.sampled.repeat_interleave(size,0).clone()
            cells=[];values=[]
            for agent in fork.agents:
                pos=agent.state.pos.clone()
                value=s.sample(pos,update_sampled_flag=False,norm=s.norm)
                # Native sample clamps pos in place before indexing its cell.
                indices=pos/s.grid_spacing
                indices[:,0]+=s.n_x_cells/2
                indices[:,1]+=s.n_y_cells/2
                indices=indices.to(torch.long)
                cells.append((indices[:,0]*s.n_y_cells+indices[:,1]).reshape(lanes,size))
                values.append(value.reshape(lanes,size))
        return SamplingFactors(torch.stack(cells,1),torch.stack(values,1),s.n_x_cells*s.n_y_cells)


class SamplingRewardRunner(TargetRewardRunner):
    oracle_class=NativeSamplingOracle
    calculate_rewards=staticmethod(conditional_sampling)
