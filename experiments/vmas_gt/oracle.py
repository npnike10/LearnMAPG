"""Full native simulator forks and exact discrete policy expectations."""
from contextlib import contextmanager
from itertools import product

import torch
from vmas.simulator.environment.environment import Environment

from utils.reward_oracles.vmas_fork import tensor_fork


@contextmanager
def isolated_simulator_rng():
    # VMAS 1.5.2 gives its environments a shared simulator RNG context.
    stream = Environment.vmas_random_state
    saved = list(stream)
    try:
        yield
    finally:
        stream[:] = saved


def shared_team_reward(rewards, worlds):
    return torch.stack([r.reshape(worlds) for r in rewards]).mean(0)


class JointRewardOracle:
    def __init__(self, env, schema):
        self.env = env
        self.schema = schema
        self.sizes = tuple(s.n for s in env.action_space)
        self.choices = torch.tensor(list(product(*(range(n) for n in self.sizes))), dtype=torch.long)

    @torch.no_grad()
    def table(self):
        with isolated_simulator_rng():
            fork = tensor_fork(self.env, self.schema, len(self.choices))
            actions = self.choices.repeat(self.env.num_envs, 1)
            _, rewards, _, _, _ = fork.step(list(actions.T))
        table = shared_team_reward(rewards, fork.num_envs).reshape(self.env.num_envs,*self.sizes)
        if min(self.sizes) != max(self.sizes):
            # EPyMARL masks the padded action labels of agents with smaller spaces.
            padding = tuple(x for n in reversed(self.sizes) for x in (0, max(self.sizes)-n))
            table = torch.nn.functional.pad(table,padding)
        return table


def agent_rewards(table, actions, probabilities, method):
    """Condition the native reward table on the appropriate executed actions."""
    if actions.size(-1)>2:
        return joint_expectations(table,actions,probabilities,method)
    p = probabilities.detach()
    x, y = actions.unbind(-1)
    row = table.gather(-2, x[..., None, None].expand(*x.shape,1,table.shape[-1])).squeeze(-2)
    col = table.gather(-1, y[..., None, None].expand(*y.shape,table.shape[-2],1)).squeeze(-1)
    expected_row = (row * p[...,1,:table.shape[-1]]).sum(-1)
    expected_col = (col * p[...,0,:table.shape[-2]]).sum(-1)
    if method=='marginal':
        return torch.stack([expected_row, expected_col], dim=-1)
    if method=='difference':
        realized = row.gather(-1,y.unsqueeze(-1))
        return realized-torch.stack([expected_col,expected_row],dim=-1)
    raise ValueError(method)

def joint_expectations(table, actions, probabilities, method):
    """Sum the full joint table against the product of the conditional policies."""
    if method not in ('marginal','difference'):
        raise ValueError(method)
    n_agents=actions.size(-1)
    n_actions=table.size(-1)
    joint=torch.cartesian_prod(*[torch.arange(n_actions,device=table.device) for _ in range(n_agents)])
    weights=probabilities.detach()
    team=table.flatten(-n_agents)
    offsets=torch.tensor([n_actions**n for n in reversed(range(n_agents))],device=actions.device)
    realized=team.gather(-1,(actions*offsets).sum(-1,keepdim=True)).squeeze(-1)
    rewards=[]
    for focal in range(n_agents):
        conditional=team
        for agent in range(n_agents):
            integrate=(agent!=focal) if method=='marginal' else (agent==focal)
            if integrate:
                factor=weights[...,agent,joint[:,agent]]
            else:
                factor=(actions[...,agent,None]==joint[:,agent])
            conditional=conditional*factor
        expectation=conditional.sum(-1)
        rewards.append(expectation if method=='marginal' else realized-expectation)
    return torch.stack(rewards,dim=-1)
