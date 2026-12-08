"""Test learned marginal rewards after transferring only a compatible behavior actor."""
import hashlib
import json
import os
from pathlib import Path
import torch
from outcome import MODES,OutcomeMarginal

PREFIX="marginal_mappo_learned_actor_init_"
MODES[PREFIX+"outcome_only"]="pure"
MODES[PREFIX+"outcome_mix"]="mix"
MODES[PREFIX+"vanilla_control"]="mix"

def digest(module):
    h=hashlib.sha256()
    for key,v in sorted(module.state_dict().items()):
        h.update(key.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class ActorPrior(OutcomeMarginal):
    def __init__(self,mac,scheme,logger,args):
        super().__init__(mac,scheme,logger,args)
        ck=Path(os.environ["OVERNIGHT_ROOT"])/"inputs/capacity/3001377"
        gate=torch.load(ck/"gate.th",map_location="cpu",weights_only=True)
        if gate["open_step"] is not None:
            raise ValueError("The designated source behavior checkpoint used a learned reward")
        actor=torch.load(ck/"agent.th",map_location=self.args.device,weights_only=True)
        self.mac.agent.load_state_dict(actor,strict=True)
        self.old_mac.agent.load_state_dict(actor,strict=True)
        assert self.critic_training_steps==0 and not self.agent_optimiser.state and not self.critic_optimiser.state
        assert not self.optimizer.state and not self.predictor.counts.any() and not any(b.size for b in self.banks)
        assert digest(self.target_critic)==digest(self.critic)
        p=Path.cwd()/"actor-init.json"
        if not p.exists():
            d=dict(source_steps=3001377,source_actor_sha256=hashlib.sha256((ck/"agent.th").read_bytes()).hexdigest(),
                   target_actor_sha256=digest(self.mac.agent),fresh_critic_sha256=digest(self.critic),
                   fresh_predictor_sha256=digest(self.predictor),target_seed=self.args.seed,all_optimizers_empty=True,
                   source_gate_open=False,target_reward_examples=0)
            tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(d,indent=2)+"\n");tmp.replace(p)
        self.first=not (Path.cwd()/"first-critic-check.json").is_file()

    def prepare_agent_rewards(self,batch,rewards,mask,t_env):
        valid=mask[...,0].bool() & batch["filled"][:,1:,0].bool()
        first=self.first
        if first:
            expected=rewards.clone()
            zero=(-self.rew_ms.mean/self.rew_ms.var.sqrt() if self.args.standardise_rewards else 0.)
            if self.args.name==PREFIX+"outcome_only":expected[valid]=zero
            if self.args.name==PREFIX+"outcome_mix":expected[valid]=.5*(rewards[valid]+zero)
            h=hashlib.sha256()
            for k in ("filled","state","actions","reward","behavior_probs"):
                h.update(batch[k].detach().cpu().contiguous().numpy().tobytes())
            self.audit=(expected,dict(rollout_sha256=h.hexdigest(),step=t_env,source=3001377,
                                       observed_events=int((batch["reward"][:,:-1,0][valid]!=0).sum())))
            self.first=False
        proposed=super().prepare_agent_rewards(batch,rewards,mask,t_env)
        return rewards if self.args.name==PREFIX+"vanilla_control" else proposed

    def train_critic_sequential(self,critic,target_critic,batch,rewards,mask):
        audit=getattr(self,"audit",None)
        if audit:
            expected,info=audit
            torch.testing.assert_close(rewards,expected,atol=1e-7,rtol=1e-6)
            info["critic_tensor_checked"]=True
            p=Path.cwd()/"first-critic-check.json";tmp=p.with_suffix(".tmp")
            tmp.write_text(json.dumps(info,indent=2)+"\n");tmp.replace(p)
            self.audit=None
        return super().train_critic_sequential(critic,target_critic,batch,rewards,mask)
