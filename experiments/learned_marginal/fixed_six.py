"""Matched continuations from a vanilla policy that already has a fitted reward model."""
import hashlib
import json
from pathlib import Path
import torch
from reward import MODES, OvernightMarginal

LEARNED="marginal_mappo_learned_fixed6m_product"
CONTROL="marginal_mappo_learned_fixed6m_vanilla_control"
MODES[LEARNED]=MODES[CONTROL]=("product","residual")
OFFSET=5148961

class FixedSix(OvernightMarginal):
    def load_models(self,path):
        super().load_models(path)
        path=Path(path)
        source=path.parent/"source.json"
        if not source.is_file():
            return
        d=json.loads(source.read_text())
        assert d["method"]=="marginal_mappo_learned_feedforward_vanilla_control"
        assert self.args.seed==d["seed"] and self.args.env_args["key"]==d["environment"] and int(path.name)==d["step"]
        assert self.args.epochs==4 and not self.args.use_rnn and self.args.eps_clip==.05
        assert self.agent_optimiser.param_groups[0]["lr"]==d["actor_lr"]==self.args.lr
        assert self.critic_optimiser.param_groups[0]["lr"]==d["actor_lr"]
        assert self.optimizer.param_groups[0]["lr"]==d["reward_lr"]==self.args.lr_R
        assert self.critic_training_steps==d["critic_updates"] and self.last_target_update_step==d["last_target"]
        for name,digest in d["hashes"].items():
            if hashlib.sha256((path/name).read_bytes()).hexdigest()!=digest:
                raise ValueError("Source checkpoint checksum mismatch: "+name)
        self.check_restore=d

    def prepare_agent_rewards(self,batch,rewards,mask,t_env):
        valid=mask[...,0].bool() & batch["filled"][:,1:,0].bool()
        if getattr(self,"check_restore",None):
            s=batch["state"][:,:-1][valid];o=batch["obs"][:,:-1][valid]
            a=batch["actions"][:,:-1,:,0][valid];pi=batch["behavior_probs"][:,:-1][valid]
            with torch.no_grad():
                expected=rewards.clone()
                m,e=self.predictor.expectations(s,o,a,pi)
                sd=self.rew_ms.var.sqrt() if self.args.standardise_rewards else 1.
                if self.args.name==LEARNED:expected[valid]+=(m-e[:,None])/sd
                digest=hashlib.sha256()
                for k in ("filled","state","actions","reward","behavior_probs"):
                    digest.update(batch[k].detach().cpu().contiguous().numpy().tobytes())
                info=dict(source=self.check_restore["step"],step=t_env,rollout_sha256=digest.hexdigest(),
                          environment_seed=self.args.seed+OFFSET,critic_updates_at_restore=self.critic_training_steps,
                          prior_reward_model_sha256=self.check_restore["hashes"]["overnight_reward.th"],
                          max_observed_correction=float((expected[valid]-rewards[valid]).abs().max()))
                self.first_critic=(expected,info)
                self.check_restore=None
        proposed=super().prepare_agent_rewards(batch,rewards,mask,t_env)
        return rewards if self.args.name==CONTROL else proposed

    def train_critic_sequential(self,critic,target_critic,batch,rewards,mask):
        first=getattr(self,"first_critic",None)
        if first:
            expected,info=first
            torch.testing.assert_close(rewards,expected,atol=1e-6,rtol=1e-6)
            info["critic_tensor_checked"]=True
            p=Path.cwd()/"first-critic-check.json";tmp=p.with_suffix(".tmp")
            tmp.write_text(json.dumps(info,indent=2)+"\n");tmp.replace(p)
            self.first_critic=None
        return super().train_critic_sequential(critic,target_critic,batch,rewards,mask)
