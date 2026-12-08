"""Continue the same target policy with active, passive, or observed rewards."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from block_learner import BlockMarginal
import block_model
from learners.ppo_learner import PPOLearner

def expectations(bundle,obs,a,pi):
    pack=lambda prefix:{k[len(prefix):]:v for k,v in bundle.items() if k.startswith(prefix)}
    src,scale=pack("source_"),pack("scale_")
    out=np.zeros(a.shape,np.float32);exe=np.zeros(len(a),np.float32)
    for u in bundle["support"]:
        joint=np.broadcast_to(u,a.shape)
        val=block_model.score(src,obs,joint)*block_model.score(scale,obs,joint)
        p=pi[:,np.arange(a.shape[1]),u];same=a==u
        left=np.column_stack((np.ones(len(a)),p[:,:-1].cumprod(1)))
        right=np.column_stack((p[:,1:][:,::-1].cumprod(1)[:,::-1],np.ones(len(a))))
        out+=val[:,None]*same*left*right;exe+=val*same.all(1)
    return out,exe

class RefinedFork(BlockMarginal):
    asset_family="refined"
    predict=staticmethod(expectations)

    def model_asset(self,base,key):
        arm="passive" if "_passive" in self.args.name else "active"
        return base/key/(arm+".npz")

    def load_models(self,path):
        path=Path(path)
        if not (path/"fork-state.th").exists():return super().load_models(path)
        key=self.args.env_args["key"].split("Foraging-",1)[-1].removesuffix("-v3")
        source=Path(os.environ["OVERNIGHT_ROOT"])/"inputs/target-fork"/key/str(self.args.seed)/"5000500"
        if source.resolve()!=path.resolve():raise ValueError("Unexpected 5M source")
        PPOLearner.load_models(self,path)
        d=torch.load(path/"fork-state.th",map_location=self.args.device,weights_only=True)
        self.target_critic.load_state_dict(d["target"]);self.critic_training_steps=d["critic_steps"]
        self.last_target_update_step=d["last_target"];vars(self.rew_ms).update(d["rew_ms"])
        assert self.agent_optimiser.param_groups[0]["lr"]==self.args.lr==.00023 and self.critic_optimiser.param_groups[0]["lr"]==.00023
        assert self.args.epochs==4 and self.args.eps_clip==.05 and self.args.q_nstep==5 and not self.args.use_rnn
        for name,model in (("agent",self.mac.agent),("critic",self.critic)):
            saved=torch.load(path/(name+".th"),map_location=self.args.device,weights_only=True)
            for k,v in model.state_dict().items():torch.testing.assert_close(v,saved[k],atol=0,rtol=0)
        self.first=True

    def prepare_agent_rewards(self,batch,rewards,mask,t_env):
        chosen=super().prepare_agent_rewards(batch,rewards,mask,t_env)
        if self.args.name.endswith("_vanilla_control"):chosen=rewards
        if getattr(self,"first",False):
            digest=hashlib.sha256()
            for k in ("filled","state","actions","reward","behavior_probs"):
                digest.update(batch[k].detach().cpu().contiguous().numpy().tobytes())
            info=dict(source=5000500,step=t_env,rollout_sha256=digest.hexdigest(),critic_updates_at_restore=self.critic_training_steps,
                      environment_seed=self.args.seed+4197031,mean=self.rew_ms.mean.item(),variance=self.rew_ms.var.item())
            (Path.cwd()/"first-critic-check.json").write_text(json.dumps(info,indent=2)+"\n")
            self.first=False
        return chosen
