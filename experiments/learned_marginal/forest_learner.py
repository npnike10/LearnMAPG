"""Learn an immediate team reward from observed joint actions and outcomes."""
from pathlib import Path
import json
import os

import numpy as np
import torch

from learners.ppo_learner import PPOLearner
from forest import expectations,fit,joint_keys
from reward import ReplayBank


class ForestMarginal(PPOLearner):
    asset_family="forest"
    predict=staticmethod(expectations)

    def refit(self,x,u,y,w,seed):
        return fit(x,u,y,self.args.n_actions,True,seed,w)

    def model_asset(self,base,key):
        return base/key/"calibrated.npz" if "_calibrated_" in self.args.name else base/"source.npz"

    def __init__(self,mac,scheme,logger,args):
        super().__init__(mac,scheme,logger,args)
        if not (args.common_reward and args.action_selector=="soft_policies" and args.mask_before_softmax):
            raise ValueError("Masked categorical collection and observed team reward required")
        self.old_mac.read_collection_policy=True
        self.online="_online_" in args.name
        self.residual="_residual" in args.name
        self.switch_step=3000000 if "_switch3m_" in args.name else 0
        self.model=None
        self.rng=np.random.default_rng(args.seed+7127)
        self.banks=[ReplayBank(32768),ReplayBank(8192)]
        self.masses=[0.,0.]
        self.last_fit=0
        if not self.online:
            base=Path(os.environ["OVERNIGHT_ROOT"])/"inputs"/self.asset_family
            key=args.env_args["key"].split("Foraging-",1)[-1].removesuffix("-v3")
            asset=self.model_asset(base,key)
            with np.load(asset) as archived:self.model=dict(archived)
            if self.model["support"].shape[1]!=args.n_agents or int(self.model["k"])!=args.n_actions:
                raise ValueError("Source reward predictor requires matching agent and action dimensions")

    def observe(self,obs,actions,raw,t_env):
        for j,which in enumerate((raw==0,raw!=0)):
            chunk=tuple(x[which].detach().cpu() for x in (obs,actions,raw))
            self.masses[j]=.999*self.masses[j]+len(chunk[0])
            self.banks[j].add(chunk)
        if self.banks[1].size<2 or not self.banks[0].size:return
        if self.model is not None and t_env-self.last_fit<100000:return
        z,e=[tuple(t[:bank.size].numpy() for t in bank.data) for bank in self.banks]
        support=np.unique(e[1],axis=0)
        zeros=np.flatnonzero(np.isin(joint_keys(z[1]),joint_keys(support)))
        if not len(zeros):return
        iz=self.rng.choice(zeros,size=min(3072,len(zeros)),replace=False)
        ie=self.rng.choice(len(e[0]),size=min(1536,len(e[0])),replace=False)
        counts=[self.masses[0]*len(zeros)/len(z[0]),self.masses[1]]
        weights=np.r_[np.full(len(iz),counts[0]/len(iz)),np.full(len(ie),counts[1]/len(ie))]
        x,u,y=(np.concatenate((a[iz],b[ie])) for a,b in zip(z,e))
        self.model=self.refit(x,u,y,weights,int(self.rng.integers(2**31)))
        self.last_fit=t_env

    def prepare_agent_rewards(self,batch,rewards,mask,t_env):
        usable=mask[...,0].bool() & batch["filled"][:,1:,0].bool()
        obs=batch["obs"][:,:-1][usable]
        acts=batch["actions"][:,:-1,:,0][usable]
        raw=batch["reward"][:,:-1,0][usable]
        pi=batch["behavior_probs"][:,:-1][usable]
        result=rewards.clone()
        if not len(obs):return result
        m,executed=self.predict(self.model,*(x.detach().cpu().numpy() for x in (obs,acts,pi)))
        m=torch.as_tensor(m,device=raw.device);exe=torch.as_tensor(executed,device=raw.device)
        sd=self.rew_ms.var.sqrt() if self.args.standardise_rewards else 1.
        mean=self.rew_ms.mean if self.args.standardise_rewards else 0.
        if t_env>=self.switch_step:
            result[usable]=rewards[usable]+(m-exe[:,None])/sd if self.residual else (m-mean)/sd
        if t_env-self.log_stats_t>=self.args.learner_log_interval:
            self.logger.log_stat("prefit_executed_reward_rmse",(exe-raw).square().mean().sqrt().item(),t_env)
            self.logger.log_stat("predicted_on_zero_mean",exe[raw==0].mean().item() if (raw==0).any() else 0.,t_env)
            self.logger.log_stat("forest_supported_joint_actions",len(self.model["support"]) if self.model else 0,t_env)
            if self.online:self.logger.log_stat("reward_event_buffer_size",self.banks[1].size,t_env)
        if self.online:self.observe(obs,acts,raw,t_env)
        return result

    def save_models(self,path):
        super().save_models(path)
        trees=({k:torch.from_numpy(np.array(v)) for k,v in self.model.items()} if self.model is not None else None)
        bank_data=[(b.size,b.cursor,tuple(x[:b.size].clone() for x in b.data) if b.data is not None else None) for b in self.banks]
        torch.save(dict(model=trees,banks=bank_data,masses=self.masses,fit=self.last_fit,
                        rng=json.dumps(self.rng.bit_generator.state),target=self.target_critic.state_dict(),
                        steps=self.critic_training_steps,last=self.last_target_update_step,
                        stats=vars(self.rew_ms) if self.args.standardise_rewards else None),Path(path)/"overnight_reward.th")

    def load_models(self,path):
        super().load_models(path)
        d=torch.load(Path(path)/"overnight_reward.th",map_location="cpu",weights_only=True)
        self.model={k:x.numpy() for k,x in d["model"].items()} if d["model"] is not None else None
        self.last_fit=d["fit"];self.rng.bit_generator.state=json.loads(d["rng"]);self.masses=d["masses"]
        for bank,(size,cursor,data) in zip(self.banks,d["banks"]):
            if data is not None:bank.add(data)
            bank.size,bank.cursor=size,cursor
        self.target_critic.load_state_dict(d["target"])
        self.critic_training_steps=d["steps"];self.last_target_update_step=d["last"]
        if d["stats"] is not None:
            vars(self.rew_ms).update({k:(v.to(self.args.device) if torch.is_tensor(v) else v) for k,v in d["stats"].items()})
