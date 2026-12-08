"""Full native simulator forks and exact discrete policy expectations."""
from contextlib import contextmanager
from copy import deepcopy
from itertools import product

import torch
from vmas.simulator.core import TorchVectorizedObject
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.environment.environment import Environment


@contextmanager
def isolated_simulator_rng():
    # VMAS 1.5.2 gives its environments a shared simulator RNG context.
    stream = Environment.vmas_random_state
    saved = list(stream)
    try:
        yield
    finally:
        stream[:] = saved


def tensor_fork(env, schema, copies, *, rows=None):
    """Deep-copy a VMAS environment, repeating each trajectory's complete state.

    A second instance with a different number of worlds identifies per-world
    tensors. Static tensors, such as geometry and colors, retain their shape.
    Every other attribute goes through ordinary Python deepcopy.
    """
    batch = env.num_envs
    assert batch != schema.num_envs
    memo = {}
    seen = set()
    vector_objects = []
    batched_distributions = []
    def visit(a, b):
        ident = id(a)
        if ident in seen or a is None:
            return
        seen.add(ident)
        if isinstance(a, torch.Tensor):
            if a.ndim and a.shape[0] == batch:
                if not isinstance(b, torch.Tensor):
                    raise ValueError(f'Missing reference tensor for {a.shape}')
                if b.shape == (schema.num_envs, *a.shape[1:]):
                    memo[ident] = a.repeat_interleave(copies, dim=0) if rows is None else a.index_select(0, rows)
                elif b.shape != a.shape:
                    raise ValueError(f'Unrecognized tensor layout {a.shape}, {b.shape}')
            return
        if isinstance(a, (list, tuple)):
            for i, item in enumerate(a):
                visit(item, b[i] if b is not None and len(b)>i else None)
        elif isinstance(a, dict):
            if b is None:
                b = {}
            named = {getattr(key, 'name', key): value for key, value in b.items()}
            for key, value in a.items():
                visit(value, named.get(getattr(key, 'name', key)))
        elif (isinstance(a, (BaseScenario,torch.distributions.Distribution)) or type(a).__module__.startswith('vmas.')) and hasattr(a, '__dict__') and not isinstance(a,type):
            if isinstance(a, TorchVectorizedObject):
                vector_objects.append(a)
            if isinstance(a,torch.distributions.Distribution) and a.batch_shape[:1]==(batch,):
                assert b.batch_shape[:1]==(schema.num_envs,)
                batched_distributions.append(a)
            for key, value in vars(a).items():
                visit(value, getattr(b, key, None))
    visit(env, schema)
    output_batch = batch * copies if rows is None else len(rows)
    fork = deepcopy(env, memo)
    for obj in vector_objects:
        memo[id(obj)]._batch_dim = output_batch
    for distribution in batched_distributions:
        memo[id(distribution)]._batch_shape = torch.Size([output_batch,*distribution.batch_shape[1:]])
    fork.num_envs = output_batch
    return fork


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
