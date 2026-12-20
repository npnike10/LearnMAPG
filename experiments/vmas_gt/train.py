"""Train MAPPO with team, marginal or difference rewards on a native VMAS task (VMAS 1.5.2)."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
from types import SimpleNamespace
import time

import numpy as np
import torch
import yaml
from components.episode_buffer import ReplayBuffer
from components.transforms import OneHot
from controllers.basic_controller import BasicMAC
from controllers.mappo_gt_controller import GroundTruthMAPPOMAC
from learners.ppo_learner import PPOLearner

from collector import VectorRunner
from oracle import agent_rewards

METHODS = {'marginal':'marginal_mappo_gt', 'team':'mappo', 'difference':'drmappo_gt'}


class Log:
    def __init__(self):
        self.latest={}
    def log_stat(self,key,value,t):
        self.latest[key]=float(value)


class ExactPPO(PPOLearner):
    """Supply per-agent VMAS rewards to the standard PPO critic update."""
    def __init__(self,mac,scheme,logger,args,method):
        super().__init__(mac,scheme,logger,args)
        self.old_mac.read_collection_policy=True
        self.method=method
        self.center_rewards=(method=='marginal')
        self.counts=Counter()

    def train(self,batch,t_env,episode_num):
        with torch.no_grad():
            valid=batch['filled'][:,1:,0].bool()
            if 'collected_gt_reward' in batch.scheme:
                self.agent_rewards=batch['collected_gt_reward'][:,:-1].detach()
            else:
                table=batch['oracle_table'][:,:-1]
                a=batch['actions'][:,:-1,:,0]
                p=batch['behavior_probs'][:,:-1]
                self.agent_rewards=agent_rewards(table,a,p,self.method)
                self.counts['table_varies']+=int(((table.flatten(2).amax(2)-table.flatten(2).amin(2)>1e-7)&valid).sum())
            real=batch['reward'][:,:-1,0]
            self.counts['agent_steps']+=self.n_agents*int(valid.sum())
            self.counts['zero_team_positive_agent']+=int(((real==0)[...,None] & valid[...,None] & (self.agent_rewards>0)).sum())
        try:
            return super().train(batch,t_env,episode_num)
        finally:
            self.agent_rewards=None


    def train_critic_sequential(self, critic, target_critic, batch, rewards, mask, bootstrap_mask):
        # PPO updates the running team statistics once before its first epoch.
        agent_rewards = self.agent_rewards
        if self.args.standardise_rewards:
            if self.center_rewards:
                agent_rewards = agent_rewards - self.rew_ms.mean
            agent_rewards = agent_rewards / self.rew_ms.var.sqrt()
        return super().train_critic_sequential(critic, target_critic, batch, agent_rewards, mask, bootstrap_mask)


def write_json(path,obj):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    os.replace(tmp,path)


def settings(task,seed,method):
    import learners.ppo_learner
    base=Path(learners.ppo_learner.__file__).resolve().parents[1]/'config'
    def read(name):
        return yaml.safe_load((base/name).read_text())
    cfg=read('default.yaml')|read('envs/gymma.yaml')|read('algs/mappo_lbf.yaml')
    return SimpleNamespace(**(cfg|dict(name=METHODS[method],env_args=task,seed=seed,device='cpu',use_cuda=False,
                reward_scalarisation='mean',test_nepisode=40,test_interval=20000,
                pg_diagnostics_enabled=False,test_initial=True,test_final=True,
                mac='basic_mac' if method=='team' else 'mappo_gt_mac',
                learner='ppo_learner' if method=='team' else METHODS[method],
                runner='vectorized_vmas_parallel',personalized_reward=method)))


def build(task,seed,method):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(1)
    args=settings(task,seed,method)
    logger=Log()
    backend=task.get('reward_backend')
    collected=method!='team' and backend in ('native_target_expectation','native_sampling_expectation','native_spread_expectation','native_passage_expectation','native_own_payoff_expectation','native_discovery_expectation')
    if collected and backend=='native_discovery_expectation':
        from discovery_oracle import DiscoveryRewardRunner
        runner=DiscoveryRewardRunner(args,logger,task,method)
    elif collected and backend=='native_own_payoff_expectation':
        from foraging_oracle import ForagingRewardRunner
        runner=ForagingRewardRunner(args,logger,task,method)
    elif collected and backend=='native_passage_expectation':
        from passage_oracle import PassageRewardRunner
        runner=PassageRewardRunner(args,logger,task,method)
    elif collected and backend=='native_spread_expectation':
        from spread_oracle import SpreadRewardRunner
        runner=SpreadRewardRunner(args,logger,task,method)
    elif collected and backend=='native_sampling_expectation':
        from sampling_oracle import SamplingRewardRunner
        runner=SamplingRewardRunner(args,logger,task,method)
    elif collected:
        from target_oracle import TargetRewardRunner
        runner=TargetRewardRunner(args,logger,task,method)
    else:
        runner=VectorRunner(args,logger,task,method)
    for k,v in runner.env_info.items():setattr(args,k,v)
    scheme={'state':{'vshape':args.state_shape},'obs':{'vshape':args.obs_shape,'group':'agents'},
            'actions':{'vshape':(1,),'group':'agents','dtype':torch.long},
            'avail_actions':{'vshape':(args.n_actions,),'group':'agents','dtype':torch.int},
            'reward':{'vshape':(1,)},'terminated':{'vshape':(1,),'dtype':torch.uint8}}
    if method!='team':
        scheme['behavior_probs']={'group':'agents','vshape':(args.n_actions,)}
        if collected:
            scheme['collected_gt_reward']={'vshape':(args.n_agents,)}
        else:
            scheme['oracle_table']={'vshape':(args.n_actions,)*args.n_agents}
    groups={'agents':args.n_agents}
    preprocess={'actions':('actions_onehot',[OneHot(out_dim=args.n_actions)])}
    buf=ReplayBuffer(scheme,groups,args.buffer_size,args.episode_limit+1,preprocess=preprocess,device='cpu')
    mac=(BasicMAC if method=='team' else GroundTruthMAPPOMAC)(buf.scheme,groups,args)
    runner.setup(scheme,groups,preprocess,mac)
    learner=PPOLearner(mac,buf.scheme,logger,args) if method=='team' else ExactPPO(mac,buf.scheme,logger,args,method)
    return args,runner,learner,buf


def evaluate(runner,episodes,bank):
    runner.eval_batch=0
    runner.eval_bank=bank
    vals=[]
    for _ in range(episodes//runner.batch_size):
        runner.run(test_mode=True)
        vals.extend(runner.last_returns)
    assert len(vals)==episodes
    return dict(mean=float(np.mean(vals)),std=float(np.std(vals,ddof=1)),episodes=vals)


def save(path,runner,learner,rows):
    states={k:getattr(learner,k).state_dict() for k in ('critic','target_critic','agent_optimiser','critic_optimiser')}
    states.update(mac=learner.mac.agent.state_dict(),old_mac=learner.old_mac.agent.state_dict(),
                  critic_steps=learner.critic_training_steps,last_target=learner.last_target_update_step,
                  rew_ms=vars(learner.rew_ms),counts=getattr(learner,'counts',{}),steps=runner.t_env,
                  train_batch=runner.train_batch,torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),
                  python_rng=random.getstate(),rows=rows)
    tmp=path.with_suffix('.pending.pt');torch.save(states,tmp);os.replace(tmp,path)


def restore(path,runner,learner):
    s=torch.load(path,weights_only=False,map_location='cpu')
    for k in ('critic','target_critic','agent_optimiser','critic_optimiser'):
        getattr(learner,k).load_state_dict(s[k])
    learner.mac.agent.load_state_dict(s['mac']);learner.old_mac.agent.load_state_dict(s['old_mac'])
    learner.critic_training_steps=s['critic_steps'];learner.last_target_update_step=s['last_target']
    vars(learner.rew_ms).update(s['rew_ms'])
    if hasattr(learner,'counts'):learner.counts.update(s['counts'])
    runner.t_env=s['steps'];runner.train_batch=s['train_batch']
    torch.set_rng_state(s['torch_rng']);np.random.set_state(s['numpy_rng']);random.setstate(s['python_rng'])
    return s['rows']


def run(task,seed,method,budget,output):
    output.mkdir(exist_ok=True,parents=True)
    args,runner,learner,buf=build(task,seed,method)
    args.t_max=budget
    config=vars(args)
    config_path=output/'config.json'
    if config_path.is_file():
        diff={k for k,v in json.loads(config_path.read_text()).items() if k!='t_max' and config[k]!=v}
        if diff:raise ValueError(f'Incompatible resumed settings: {diff}')
    write_json(config_path,config)
    ck=output/'checkpoint.pt'
    if ck.exists():
        rows=restore(ck,runner,learner)
    else:
        rows=[dict(step=0,**evaluate(runner,args.test_nepisode,0))]
    start=time.monotonic();start_step=runner.t_env
    last_bucket=runner.t_env//args.test_interval
    def status(state):
        return dict(status=state,steps=runner.t_env,target=budget,seed=seed,method=method,task=task['id'],
                    steps_per_second=(runner.t_env-start_step)/max(time.monotonic()-start,1),
                    counts=dict(getattr(learner,'counts',{})))
    write_json(output/'eval.json',rows)
    write_json(output/'status.json',status('running'))
    while runner.t_env<budget:
        b=runner.run()
        buf.insert_episode_batch(b)
        sampled=buf.sample(args.batch_size)
        learner.train(sampled[:,:sampled.max_t_filled()],runner.t_env,runner.train_batch*runner.batch_size)
        bucket=runner.t_env//args.test_interval
        if bucket>last_bucket or runner.t_env>=budget:
            rows.append(dict(step=runner.t_env,**evaluate(runner,args.test_nepisode,0)))
            last_bucket=bucket
            save(ck,runner,learner,rows)
            write_json(output/'eval.json',rows)
            write_json(output/'status.json',status('running'))
            print(task['id'],method,seed,runner.t_env,round(rows[-1]['mean'],4),round(status('running')['steps_per_second']),flush=True)
        elif runner.train_batch%10==0:
            write_json(output/'status.json',status('running'))
    stage_checkpoint=output/f'checkpoint-{budget}.pt'
    if ck.is_file() and not stage_checkpoint.exists():
        # Each subsequent save replaces checkpoint.pt atomically. This link keeps the stage.
        os.link(ck,stage_checkpoint)
    holdout=evaluate(runner,100,1)
    write_json(output/f'holdout-{budget}.json',dict(step=runner.t_env,**holdout))
    write_json(output/'status.json',status('complete'))
    runner.close_env()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="From the repository root: PYTHONPATH=src python experiments/vmas_gt/train.py "
               "mpe-world-comm-6foragers-2food-0adversaries marginal 1 200000 results/vmas-world-comm/marginal-1",
    )
    parser.add_argument('task', help='Scenario ID from the adjacent tasks.json')
    parser.add_argument('method', choices=METHODS)
    parser.add_argument('seed', type=int)
    parser.add_argument('budget', type=int, help='Total environment steps, including resumed steps')
    parser.add_argument('output', type=Path, help='Run directory for this method and seed')
    args = parser.parse_args()
    tasks = {task['id']: task for task in json.loads(Path(__file__).with_name('tasks.json').read_text())}
    if args.task not in tasks:
        parser.error(f"Unknown task {args.task!r}. Available tasks: {', '.join(sorted(tasks))}")
    if args.budget < 1:
        parser.error('The environment-step budget must be positive.')
    run(tasks[args.task], args.seed, args.method, args.budget, args.output)
