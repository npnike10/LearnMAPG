"""RWARE screening entry point; the repository PPO update and standard sampler are reused."""
from functools import partial
from pathlib import Path
import random
import runpy
import sys
import numpy as np
import torch
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src))
import run
from controllers.mappo_gt_controller import GroundTruthMAPPOMAC
from envs import REGISTRY as environments
from envs.gymma import GymmaWrapper
from learners.ppo_learner import PPOLearner
from main_mappo_gt import PolicyReplayBuffer
from runners.parallel_runner import ParallelRunner
from utils.rware_marginal_reward import marginal_delivery_reward


class ContextBuffer(PolicyReplayBuffer):
    def __init__(self,scheme,groups,*args,context_length,**kwargs):
        scheme['reward_oracle_context']={'vshape':(context_length,),'dtype':torch.float64}
        super().__init__(scheme,groups,*args,**kwargs)


class RwareRunner(ParallelRunner):
    def get_env_info(self):
        info=super().get_env_info()
        self.args.reward_oracle_spec=info['reward_oracle_spec']
        run.ReplayBuffer=partial(ContextBuffer,context_length=info['reward_oracle_spec']['length'])
        return info

    def _log(self,returns,stats,prefix):
        if prefix=='test_':self.logger.log_stat('test_episode_count',len(returns),self.t_env)
        super()._log(returns,stats,prefix)


class MarginalRwarePPO(PPOLearner):
    def __init__(self,mac,scheme,logger,args):
        if (args.env_args['key'] not in {'rware:rware-tiny-4ag-v2','rware:rware-tiny-4ag-hard-v2','rware:rware-small-4ag-hard-v2',
                                        'rware:rware-small-12ag-hard-v2','rware:rware-medium-12ag-hard-v2'} or args.action_selector!='soft_policies' or
            not args.mask_before_softmax or args.standardise_rewards or not args.common_reward or args.reward_scalarisation!='sum'):
            raise ValueError('Expected the tuned individual RWARE configuration.')
        super().__init__(mac,scheme,logger,args)
        self.old_mac.read_collection_policy=True

    def train(self,batch,t_env,episode_num):
        valid=batch['filled'][:,1:,0].bool()
        probs=batch['behavior_probs'][:,:-1].detach()
        self.agent_rewards=torch.zeros_like(probs[...,0])
        truth=marginal_delivery_reward(
            batch['reward_oracle_context'][:,:-1][valid].cpu().numpy(),batch['actions'][:,:-1,:,0][valid].cpu().numpy(),
            probs[valid].cpu().numpy(),self.args.reward_oracle_spec)
        self.agent_rewards[valid]=torch.from_numpy(truth).to(probs.device)
        try:
            super().train(batch,t_env,episode_num)
        finally:
            self.agent_rewards=None
        if self.args.save_model and t_env>self.args.t_max:
            path=Path(self.args.local_results_path)/'models'/self.args.unique_token/str(t_env)
            path.mkdir(parents=True,exist_ok=True)
            self.save_models(str(path))

    def train_critic_sequential(self, critic, target, batch, rewards, mask, bootstrap_mask):
        return super().train_critic_sequential(critic, target, batch, self.agent_rewards, mask, bootstrap_mask)

    def save_models(self,path):
        super().save_models(path)
        torch.save(dict(target_critic=self.target_critic.state_dict(),old_actor=self.old_mac.agent.state_dict(),
                        critic_training_steps=self.critic_training_steps,last_target_update_step=self.last_target_update_step,
                        torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate()),
                   Path(path)/'ppo_training_state.th')


if __name__=='__main__':
    environments['gymma']=partial(GymmaWrapper,neural_reward_context=True)
    run.r_REGISTRY=dict(run.r_REGISTRY,parallel=RwareRunner)
    run.mac_REGISTRY=dict(run.mac_REGISTRY,mappo_gt_mac=GroundTruthMAPPOMAC)
    run.le_REGISTRY=dict(run.le_REGISTRY,marginal_mappo_gt_rware=MarginalRwarePPO)
    runpy.run_path(str(src/'main.py'),run_name='__main__')
