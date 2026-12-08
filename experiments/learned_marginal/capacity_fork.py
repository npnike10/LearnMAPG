"""Continue a common vanilla checkpoint with matched refitted scalar / current-GRU predictors."""
from pathlib import Path
import json
import os
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from learners.ppo_learner import PPOLearner
from learners.marginal_mappo_learned import exact_marginals
from modules.rewards.dr_reinforceR_centralized_reward import CentralizedRewardNetwork

class CurrentStateReward(nn.Module):
    def __init__(self,scheme,args,gru):
        super().__init__()
        self.net=CentralizedRewardNetwork(scheme,args)
        self.gru=gru
        if gru:
            self.cell=nn.GRUCell(self.net.fc1.in_features+1,64)
            self.out=nn.Linear(64,128,bias=False)

    def context(self,s,age):
        if not self.gru:
            return s.new_zeros(len(s),128)
        token=s.new_zeros(len(s),self.net.fc1.in_features+1)
        token[:,:s.shape[1]]=s
        token[:,-1]=1
        hidden=s.new_zeros(len(s),64)
        for t in range(4):
            hidden=torch.where((age>t)[:,None],self.cell(token,hidden),hidden)
        return self.out(hidden)

    def direct(self,s,a,ctx):
        x=torch.cat((s,F.one_hot(a,self.net.n_actions).flatten(-2).to(s.dtype)),-1)
        x=F.relu(self.net.fc1(x)+ctx)
        return self.net.fc3(F.relu(self.net.fc2(x))).squeeze(-1)

    @torch.no_grad()
    def marginal(self,s,a,p,age,chunk=16384):
        n,k=p.shape[1:]
        ctx=self.context(s,age)
        layer=self.net.fc1
        state_part=F.linear(s,layer.weight[:,:s.shape[-1]],layer.bias)+ctx
        lookup=layer.weight[:,s.shape[-1]:].reshape(-1,n,k).permute(1,2,0)
        out=torch.zeros_like(p[:,:,0])
        powers=k**torch.arange(n,device=s.device)
        for i in range(0,k**n,chunk):
            ids=torch.arange(i,min(i+chunk,k**n),device=s.device)
            joint=(ids[:,None]//powers)%k
            action_part=lookup[torch.arange(n,device=s.device),joint].sum(1)
            width=max(1,chunk//len(ids))
            for start in range(0,len(s),width):
                sl=slice(start,start+width)
                x=F.relu(state_part[sl,None,:]+action_part[None])
                values=self.net.fc3(F.relu(self.net.fc2(x))).squeeze(-1)
                mass=p[sl].transpose(1,2).gather(1,joint.expand(len(values),-1,-1))
                one=torch.ones_like(mass[...,:1])
                left=torch.cat((one,mass[...,:-1].cumprod(-1)),-1)
                right=torch.cat((mass[...,1:].flip((-1,)).cumprod(-1).flip((-1,)),one),-1)
                out[sl]+=(values[...,None]*left*right*(joint==a[sl,None,:])).sum(1)
        return out

class CapacityFork(PPOLearner):
    needs_executed = False
    def __init__(self,mac,scheme,logger,args):
        super().__init__(mac,scheme,logger,args)
        self.old_mac.read_collection_policy=True
        self.arch="current_gru" if "gru" in args.name.split("_") else "scalar"
        self.location=Path(os.environ["OVERNIGHT_ROOT"])/"inputs/capacity"
        if args.name=="marginal_mappo_learned_transfer_independent_pure_gru":
            self.location=self.location.parent/"independent-gru"/str(args.seed)
            source=json.loads((self.location/"source.json").read_text())
            assert source["source_seed"]==args.seed and source["status"]=="ready"
            for file,key in (("training.npz","training_sha256"),("models.th","model_sha256")):
                assert hashlib.sha256((self.location/file).read_bytes()).hexdigest()==source[key]
        ck=torch.load(self.location/"models.th",map_location=args.device,weights_only=True)
        with torch.random.fork_rng(devices=[]):
            self.model=CurrentStateReward(scheme,args,self.arch=="current_gru").to(args.device)
        if self.arch=="scalar": self.model.net.load_state_dict(ck["models"][self.arch])
        else: self.model.load_state_dict(ck["models"][self.arch])
        self.fit_mean,self.fit_sd=ck["mean"],ck["scale"]
        self.opt=torch.optim.Adam(self.model.parameters(),lr=args.lr_R)
        self.rng=torch.Generator(device=args.device).manual_seed(args.seed+2741)
        with np.load(self.location/"training.npz") as f:
            self.archive=tuple(torch.as_tensor(f[k],device=args.device) for k in ("s","a","age","r"))
        self.check_first=True

    def targets(self,marginal,executed,observed):
        return (marginal-self.rew_ms.mean)/self.rew_ms.var.sqrt()

    def prepare_agent_rewards(self,batch,rewards,mask,t_env):
        keep=mask[...,0].bool() & batch["filled"][:,1:,0].bool()
        s=batch["state"][:,:-1][keep]
        a=batch["actions"][:,:-1,:,0][keep]
        p=batch["behavior_probs"][:,:-1][keep]
        age=torch.arange(keep.shape[1],device=s.device)[None,:].expand_as(keep)[keep].clamp_max(4)
        raw=batch["reward"][:,:-1,0][keep]
        out=rewards.clone()
        if not len(s):return out
        with torch.no_grad():
            m=self.model.marginal(s,a,p,age)
            raw_m=m*self.fit_sd+self.fit_mean
            ex=(self.model.direct(s,a,self.model.context(s,age))*self.fit_sd+self.fit_mean
                if self.needs_executed else None)
            out[keep]=self.targets(raw_m,ex,raw)
            if self.check_first:
                if self.args.name.endswith("_vanilla_control"):
                    torch.testing.assert_close(out[keep],rewards[keep],rtol=2e-5,atol=2e-5)
                digest=hashlib.sha256()
                for tensor in (s,a,p,raw):
                    digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
                self.first_rollout_digest=digest.hexdigest()
                ss,aa,pp=s[:8],a[:8],p[:8]
                c=self.model.context(ss,age[:8])
                direct=lambda xx,u:self.model.direct(xx,u,c[:,None])
                literal=exact_marginals(direct,ss,aa,pp,128)
                torch.testing.assert_close(literal,m[:8],atol=2e-5,rtol=2e-5)
                self.expected=self.targets(literal*self.fit_sd+self.fit_mean,ex[:8] if ex is not None else None,raw[:8])
                self.first_locations=keep.nonzero()[:8]
        for _ in range(4):
            live=torch.randint(len(s),(64,),device=s.device,generator=self.rng)
            saved=torch.randint(len(self.archive[0]),(64,),device=s.device,generator=self.rng)
            x,u,t,y=(torch.cat((cur[live],bank[saved])) for cur,bank in zip((s,a,age,raw),self.archive))
            z=(y-self.fit_mean)/self.fit_sd
            loss=F.mse_loss(self.model.direct(x,u,self.model.context(x,t)),z)
            self.opt.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(),self.args.grad_norm_);self.opt.step()
        return out

    def train_critic_sequential(self,critic,target,batch,rewards,mask):
        if self.check_first:
            at=self.first_locations
            actual=rewards[at[:,0],at[:,1]]
            torch.testing.assert_close(actual,self.expected,atol=2e-4,rtol=3e-5)
            report=dict(architecture=self.arch,rows=len(at),critic_error=float((actual-self.expected).abs().max()),
                        rollout_sha256=self.first_rollout_digest)
            (Path.cwd()/"first-critic-check.json").write_text(json.dumps(report))
            self.check_first=False
        return super().train_critic_sequential(critic,target,batch,rewards,mask)

    def load_models(self,path):
        path=Path(path)
        super().load_models(path)
        if (path/"overnight_reward.th").exists():
            d=torch.load(path/"overnight_reward.th",map_location=self.args.device,weights_only=True)
            self.model.load_state_dict(d["model"]);self.opt.load_state_dict(d["optimizer"])
            self.rng.set_state(d["rng"].cpu()); stats=d["stats"]
        else:
            if path.resolve()!=(self.location/"3001377").resolve():raise ValueError("Unexpected warm-up checkpoint")
            d=torch.load(path/"gate.th",map_location=self.args.device,weights_only=True)
            if d["open_step"] is not None:raise ValueError("Warm-up used marginal rewards")
            stats=torch.load(path/"marginal_reward.th",map_location=self.args.device,weights_only=True)[2]["rew_ms"]
        self.target_critic.load_state_dict(d["target"])
        self.critic_training_steps=d["steps"];self.last_target_update_step=d["last"]
        vars(self.rew_ms).update(stats)
        assert self.agent_optimiser.param_groups[0]["lr"]==self.args.lr==.00023
        assert self.critic_optimiser.param_groups[0]["lr"]==.00023 and self.opt.param_groups[0]["lr"]==.00043
        assert self.args.epochs==4 and self.args.eps_clip==.05 and self.args.q_nstep==5
        for k,v in self.mac.agent.state_dict().items():
            torch.testing.assert_close(v.cpu(),torch.load(path/"agent.th",map_location="cpu",weights_only=True)[k],rtol=0,atol=0)
        print("Restored",self.arch,path,"critic updates",self.critic_training_steps,flush=True)

    def save_models(self,path):
        super().save_models(path)
        torch.save(dict(model=self.model.state_dict(),optimizer=self.opt.state_dict(),rng=self.rng.get_state(),
                        target=self.target_critic.state_dict(),steps=self.critic_training_steps,
                        last=self.last_target_update_step,stats=vars(self.rew_ms)),Path(path)/"overnight_reward.th")


class TransferFork(CapacityFork):
    """Only the reward predictor and its observed source examples cross tasks."""
    needs_executed=True

    def targets(self,marginal,executed,observed):
        target_sd=self.rew_ms.var.sqrt()
        if self.args.name.endswith("_vanilla_control"):
            return ((observed-self.rew_ms.mean)/target_sd)[:,None].expand_as(marginal)
        correction_sd=torch.maximum(target_sd,self.fit_sd)
        if "_residual_" in self.args.name:
            return ((observed[:,None]-self.rew_ms.mean)/target_sd
                    +(marginal-executed[:,None])/correction_sd)
        return (marginal-self.rew_ms.mean)/correction_sd


class CapacityVanilla(CapacityFork):
    def targets(self,marginal,executed,observed):
        value=(observed-self.rew_ms.mean)/self.rew_ms.var.sqrt()
        return value[:,None].expand_as(marginal)
