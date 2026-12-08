"""Native vectorized VMAS environment interface for EPyMARL's ParallelRunner loop."""
from collections import Counter
from copy import deepcopy

import numpy as np
import torch
import vmas

from runners.parallel_runner import ParallelRunner
from oracle import JointRewardOracle, isolated_simulator_rng, shared_team_reward


def make_world(task, batch, seed):
    return vmas.make_env(task['scenario'], num_envs=batch, device='cpu', continuous_actions=False,
                         terminated_truncated=True, max_steps=task['horizon'], seed=seed, **task['options'])


def observations(obs, width):
    padded=[torch.nn.functional.pad(x.reshape(x.shape[0],-1),(0,width-x[0].numel())) for x in obs]
    return torch.stack(padded,1).numpy()


class Lane:
    def __init__(self, backend, index):
        self.backend = backend
        self.index = index
    def send(self, message):
        self.backend.pending[self.index] = message
    def recv(self):
        if self.index in self.backend.pending:
            self.backend.dispatch()
        return self.backend.messages.pop(self.index)


class VectorRunner(ParallelRunner):
    """Each existing runner lane receives one row of a batched native VMAS step."""
    def __init__(self, args, logger, task, method):
        self.args=args
        self.logger=logger
        self.batch_size=args.batch_size_run
        self.episode_limit=task['horizon']
        if task.get('backend')=='independent':
            from independent import IndependentWorlds
            self.env=IndependentWorlds(make_world,task,self.batch_size,args.seed)
        else:
            self.env=make_world(task,self.batch_size,args.seed)
        self.width=max(int(np.prod(s.shape)) for s in self.env.observation_space)
        self.n=self.env.n_agents
        sizes=[int(space.n) for space in self.env.action_space]
        self.avail=(np.arange(max(sizes))[None,:] < np.asarray(sizes)[:,None]).astype(np.int32)
        self.env_info=dict(n_agents=self.n,n_actions=max(sizes),obs_shape=self.width,state_shape=self.n*self.width,
                           episode_limit=self.episode_limit)
        self.oracle=None
        if method in ('marginal','difference') and task.get('backend') == 'independent':
            self.oracle=self.env
        elif method in ('marginal','difference'):
            with isolated_simulator_rng():
                schema=make_world(task,self.batch_size+1,args.seed)
                schema.step([torch.zeros(schema.num_envs,dtype=torch.long) for _ in sizes])
            self.oracle=JointRewardOracle(self.env,schema)
        self.parent_conns=[Lane(self,i) for i in range(self.batch_size)]
        self.pending={};self.messages={}
        self.t=self.t_env=0
        self.train_returns=[];self.test_returns=[]
        self.train_stats={};self.test_stats={}
        self.log_train_stats_t=-100000
        self.train_batch=0
        self.eval_batch=0
        self.eval_bank=0
        self.counts=Counter()
        self.last_returns=[]

    def run(self, test_mode=False):
        self.testing=test_mode
        if test_mode:
            # Paired, independent evaluation RNG. Training randomness is unaffected.
            seed=np.random.SeedSequence([self.args.seed,45931,self.eval_bank,self.eval_batch]).generate_state(1)[0]
            self.eval_batch+=1
        else:
            seed=np.random.SeedSequence([self.args.seed,25237,self.train_batch]).generate_state(1)[0]
            self.train_batch+=1
        self.reset_seed=int(seed)
        if test_mode:
            with torch.random.fork_rng(devices=[]), isolated_simulator_rng():
                torch.manual_seed(int(seed)^0x691AC)
                return super().run(True)
        return super().run(False)

    def dispatch(self):
        pending=self.pending
        self.pending={}
        assert len({x[0] for x in pending.values()})==1
        cmd=next(iter(pending.values()))[0]
        if cmd=='get_stats':
            self.messages.update({i:{} for i in pending})
            return
        if cmd=='reset':
            obs=self.env.reset(seed=self.reset_seed)
            rewards=done=None
            self.episode_totals=np.zeros(self.batch_size)
        elif cmd=='step':
            actions=torch.zeros((self.batch_size,self.n),dtype=torch.long)
            for i,(_,a) in pending.items():
                actions[i]=torch.as_tensor(a)
            active=list(pending)
            table=None
            if self.oracle is not None and not self.testing:
                table=self.oracle.table()
            obs,rs,term,cut,_=self.env.step(list(actions.T))
            rewards=shared_team_reward(rs,self.batch_size)
            done=(term|cut).numpy()
            self.episode_totals[active]+=rewards[active].numpy()
            if table is not None:
                realized=table[(torch.arange(self.batch_size),*actions.unbind(-1))]
                torch.testing.assert_close(realized[active],rewards[active],rtol=2e-5,atol=2e-5)
                self.batch.update({'oracle_table':table[active]},bs=active,ts=self.t,mark_filled=False)
        else:
            raise ValueError(cmd)
        data=observations(obs,self.width)
        for i in pending:
            item=dict(state=data[i].ravel(),obs=data[i],avail_actions=self.avail)
            if rewards is not None:
                # Match Gymma's legacy VMAS terminal flags, including TimeLimit.
                item.update(reward=rewards[i].item(),terminated=bool(done[i]),info={})
            self.messages[i]=item
        if rewards is not None and self.testing:
            self.last_returns=self.episode_totals.tolist()

    def close_env(self):
        if hasattr(self.env,'close'):
            self.env.close()
        self.env=None
        self.oracle=None
