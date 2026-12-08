"""Immediate marginal rewards from reward-weighted action distributions.

For either sign, q_i(a|x) is the action distribution weighted by absolute
reward. Its ratio to the collection policy, times E[R_sign | x], is the
conditional mean for agent i's chosen action. x includes the collection
policies. An additive team model has exactly these teammate expectations.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from learners.ppo_learner import PPOLearner
from reward import OvernightMarginal, ReplayBank

MODES = {"marginal_mappo_learned_outcome_mix": "mix",
         "marginal_mappo_learned_outcome_residual": "residual",
         "marginal_mappo_learned_outcome_only": "pure"}

class OutcomeReward(nn.Module):
    def __init__(self,state_dim,obs_dim,n,k):
        super().__init__()
        self.n,self.k=n,k
        self.context=nn.Sequential(nn.Linear(state_dim+n*k,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU())
        self.event=nn.Linear(128,3)
        self.amount=nn.Linear(128,2)
        self.tilt=nn.Sequential(nn.Linear(128+obs_dim+n,64),nn.ReLU(),nn.Linear(64,2*k))
        nn.init.zeros_(self.amount.weight); nn.init.zeros_(self.amount.bias)
        nn.init.zeros_(self.tilt[-1].weight); nn.init.zeros_(self.tilt[-1].bias)
        self.register_buffer("ident",torch.eye(n))
        self.register_buffer("counts",torch.zeros(3))
        self.register_buffer("amount_sums",torch.zeros(2))

    def features(self,s,o,pi):
        x=self.context(torch.cat((s,pi.flatten(1)),-1))
        agent=torch.cat((x[:,None].expand(-1,self.n,-1),o,self.ident[None].expand(len(s),-1,-1)),-1)
        logits=self.tilt(agent).reshape(len(s),self.n,2,self.k)
        # Exponentiate relative logits to keep the ratio defined at zero behavior probability.
        weights=(logits-logits.amax(-1,keepdim=True)).clamp_min(-30).exp()
        ratios=weights/(pi[:,:,None,:]*weights).sum(-1,keepdim=True).clamp_min(1e-30)
        amounts=F.softplus(self.amount(x))/math.log(2)
        return self.event(x),amounts,ratios

    def expectations(self,s,o,a,pi):
        if not bool((self.counts[1:]>0).any()):
            return s.new_zeros(len(s),self.n),s.new_zeros(len(s))
        logits,amount_ratios,ratios=self.features(s,o,pi)
        prior=self.counts/self.counts.sum()
        probability=(logits+prior.clamp_min(1e-30).log()).masked_fill(self.counts==0,-torch.inf).softmax(-1)
        value=probability[:,1:]*amount_ratios*(self.amount_sums/self.counts[1:].clamp_min(1e-12))
        signed=value*value.new_tensor([1.,-1.])
        mu=signed.sum(-1)
        taken=ratios.gather(-1,a[:,:,None,None].expand(-1,-1,2,1)).squeeze(-1)
        marginal=(taken*signed[:,None,:]).sum(-1)
        # Mean-centered additive effects give a team predictor with these exact marginals.
        team=mu+(marginal-mu[:,None]).sum(-1)
        return marginal,team

class OutcomeMarginal(OvernightMarginal):
    def __init__(self,mac,scheme,logger,args):
        PPOLearner.__init__(self,mac,scheme,logger,args)
        if not (args.common_reward and args.action_selector=="soft_policies" and args.mask_before_softmax):
            raise ValueError("Recorded masked behavior policies and a team reward are required")
        self.old_mac.read_collection_policy=True
        self.mode=MODES[args.name]
        with torch.random.fork_rng(devices=[]):
            self.predictor=OutcomeReward(scheme["state"]["vshape"],scheme["obs"]["vshape"],
                                         args.n_agents,args.n_actions).to(args.device)
        self.optimizer=torch.optim.Adam(self.predictor.parameters(),lr=args.lr_R)
        self.generator=torch.Generator(device=args.device).manual_seed(args.seed+48017)
        self.banks=[ReplayBank(16384) for _ in range(3)]
        self.masses=[];self.covariance=0.;self.variance=0.

    def fit_events(self,s,o,a,pi,raw):
        model=self.predictor
        cls=(raw>0).long()+2*(raw<0).long()
        with torch.no_grad():
            model.counts.mul_(.99).add_(torch.bincount(cls,minlength=3))
            model.amount_sums.mul_(.99).add_(torch.stack((raw.clamp_min(0).sum(),(-raw).clamp_min(0).sum())))
        for j,bank in enumerate(self.banks):
            match=cls==j
            bank.add(tuple(x[match] for x in (s,o,a,pi,raw)))
        active=[i for i,b in enumerate(self.banks) if b.size]
        if len(active)<2 and active==[0]:
            return
        for _ in range(4):
            pieces=[self.banks[i].draw(64,self.generator) for i in active]
            xx,oo,aa,pp,rr=[torch.cat(z) for z in zip(*pieces)]
            labels=(rr>0).long()+2*(rr<0).long()
            logits,amount,ratios=model.features(xx,oo,pp)
            loss=F.cross_entropy(logits.masked_fill(model.counts==0,-torch.inf),labels)
            for j in active:
                if j==0:continue
                at=labels==j
                typical=(model.amount_sums[j-1]/model.counts[j]).clamp_min(1e-12)
                rel=rr[at].abs()/typical
                loss=loss+F.mse_loss(amount[at,j-1],rel)
                chosen=aa[at,:,None]
                likelihood=(pp[at]*ratios[at,:,j-1]).gather(-1,chosen).squeeze(-1)
                weights=rel/rel.mean().clamp_min(1e-12)
                loss=loss-(weights[:,None]*likelihood.clamp_min(1e-30).log()).mean()
            self.optimizer.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),self.args.grad_norm_)
            self.optimizer.step()

    def prepare_agent_rewards(self,batch,rewards,mask,t_env):
        valid=mask[...,0].bool() & batch["filled"][:,1:,0].bool()
        s=batch["state"][:,:-1][valid];o=batch["obs"][:,:-1][valid]
        a=batch["actions"][:,:-1,:,0][valid];pi=batch["behavior_probs"][:,:-1][valid]
        raw=batch["reward"][:,:-1,0][valid]
        out=rewards.clone()
        if not len(raw):return out
        with torch.no_grad():
            marginal,executed=self.predictor.expectations(s,o,a,pi)
            mu=self.rew_ms.mean if self.args.standardise_rewards else 0.
            sd=self.rew_ms.var.sqrt() if self.args.standardise_rewards else 1.
            if self.mode=="pure":
                out[valid]=(marginal-mu)/sd
            elif self.mode=="mix":
                out[valid]=.5*(rewards[valid]+(marginal-mu)/sd)
            else:
                out[valid]=rewards[valid]+(marginal-executed[:,None])/sd
            if t_env-self.log_stats_t>=self.args.learner_log_interval:
                self.logger.log_stat("prefit_executed_reward_rmse",(executed-raw).square().mean().sqrt().item(),t_env)
                self.logger.log_stat("reward_event_buffer_size",self.banks[1].size+self.banks[2].size,t_env)
        self.fit_events(s,o,a,pi,raw)
        return out
