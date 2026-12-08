"""Verify the full PPO training reward when a successful residual policy switches to pure credit."""
import hashlib
import json
from pathlib import Path
import torch

from reward import MODES,OvernightMarginal

PURE="marginal_mappo_learned_late9m_pure"
CONTROL="marginal_mappo_learned_late9m_residual_control"
HALF="marginal_mappo_learned_late9m_half"
MODES[HALF]=("product","pure")
MODES[PURE]=("product","pure")
MODES[CONTROL]=("product","residual")
OFFSET=9071111


class LatePurity(OvernightMarginal):
    def load_models(self,path):
        super().load_models(path)
        path=Path(path);source=path.parent/"source.json"
        if not source.exists():
            return
        d=json.loads(source.read_text())
        assert d["method"]=="marginal_mappo_learned_residual_product"
        assert self.args.seed==d["seed"] and self.args.env_args["key"]==d["environment"]
        assert int(path.name)==d["step"] and not self.args.use_rnn and self.args.epochs==4
        assert abs(self.args.eps_clip-.05)<1e-10 and self.args.standardise_rewards
        assert self.agent_optimiser.param_groups[0]["lr"]==d["actor_lr"]==self.args.lr
        assert self.critic_optimiser.param_groups[0]["lr"]==d["actor_lr"]
        assert self.optimizer.param_groups[0]["lr"]==d["reward_lr"]==self.args.lr_R
        assert self.critic_training_steps==d["critic_updates"] and self.last_target_update_step==d["last_target"]
        assert [b.size for b in self.banks]==d["bank_sizes"]
        for name,digest in d["hashes"].items():
            assert hashlib.sha256((path/name).read_bytes()).hexdigest()==digest
        self.check_restore=d

    @torch.no_grad()
    def literal(self,s,o,actions,probs):
        n,k=probs.shape
        combos=torch.cartesian_prod(*(torch.arange(k) for _ in range(n))).to(actions.device)
        values=[]
        for agent in range(n):
            sample=combos[combos[:,agent]==actions[agent]]
            others=[j for j in range(n) if j!=agent]
            wt=torch.stack([probs[j,sample[:,j]] for j in others],dim=1).prod(1)
            total=torch.zeros((),dtype=torch.double,device=actions.device)
            for choices,weights in zip(sample.split(1024),wt.split(1024)):
                terms=self.predictor.joint(s.expand(len(choices),-1),o.expand(len(choices),-1,-1),choices)
                total+=(terms.double()*weights.double()).sum()
            values.append(total)
        return torch.stack(values)

    def prepare_agent_rewards(self,batch,rewards,mask,t_env):
        halfway=self.args.name==HALF
        if halfway:
            tested=mask[...,0].bool() & batch["filled"][:,1:,0].bool()
            with torch.no_grad():
                executed=self.predictor.joint(batch["state"][:,:-1][tested],batch["obs"][:,:-1][tested],
                                              batch["actions"][:,:-1,:,0][tested])
                raw=batch["reward"][:,:-1,0][tested]
                half_delta=.5*(raw-executed)[:,None]/self.rew_ms.var.sqrt()
        if getattr(self,"check_restore",None):
            valid=mask[...,0].bool() & batch["filled"][:,1:,0].bool()
            s,o,a,pi=[x[:,:-1][valid] for x in (batch["state"],batch["obs"],batch["actions"].squeeze(-1),batch["behavior_probs"])]
            with torch.no_grad():
                m,e=self.predictor.expectations(s,o,a,pi)
                for row in range(min(2,len(s))):
                    truth=self.literal(s[row:row+1],o[row:row+1],a[row],pi[row])
                    torch.testing.assert_close(m[row].double(),truth,atol=1e-6,rtol=1e-5)
                sd=self.rew_ms.var.sqrt()
                expect=rewards.clone()
                if self.mode=="pure":
                    expect[valid]=(m-self.rew_ms.mean)/sd
                    if halfway:expect[valid]+=.5*(batch["reward"][:,:-1,0][valid][:,None] - e[:,None])/sd
                else:
                    expect[valid]+=(m-e[:,None])/sd
                digest=hashlib.sha256()
                for name in ("filled","state","actions","reward","behavior_probs"):
                    digest.update(batch[name].detach().cpu().contiguous().numpy().tobytes())
                probe=dict(source_step=self.check_restore["step"],source_hash=self.check_restore["hashes"]["overnight_reward.th"],
                           actor_hash=self.check_restore["hashes"]["agent.th"],seed=self.args.seed,mode="half" if halfway else self.mode,
                           rollout_hash=digest.hexdigest(),exhaustive_rows=min(2,len(s)),step=t_env)
                self.first_critic=(expect,probe)
                self.check_restore=None
        result=super().prepare_agent_rewards(batch,rewards,mask,t_env)
        if halfway:result[tested]+=half_delta
        return result

    def train_critic_sequential(self,critic,target_critic,batch,rewards,mask):
        first=getattr(self,"first_critic",None)
        if first is not None:
            expected,probe=first
            torch.testing.assert_close(rewards,expected,atol=1e-6,rtol=1e-6)
            probe["critic_reward_checked"]=True
            p=Path.cwd()/"first-critic-check.json";tmp=p.with_suffix(".tmp")
            tmp.write_text(json.dumps(probe,indent=2)+"\n");tmp.replace(p)
            self.first_critic=None
        return super().train_critic_sequential(critic,target_critic,batch,rewards,mask)
