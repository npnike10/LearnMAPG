"""A sign-specific event likelihood with exact action marginalization and a magnitude head."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from outcome import MODES, OutcomeMarginal

RESIDUAL="marginal_mappo_learned_hurdle_residual"
PURE="marginal_mappo_learned_hurdle_only"
MODES[RESIDUAL]="residual"
MODES[PURE]="pure"

class HurdleReward(nn.Module):
    def __init__(self,state_dim,obs_dim,agents,actions,rank=8):
        super().__init__()
        self.n,self.k,self.rank=agents,actions,rank
        self.state=nn.Sequential(nn.Linear(state_dim,128),nn.ReLU())
        self.mixture=nn.Linear(128,1+2*rank)
        self.log_amount=nn.Linear(128,2*rank)
        self.gate=nn.Sequential(nn.Linear(obs_dim,64),nn.ReLU(),nn.Linear(64,actions*2*rank))
        self.register_buffer("counts",torch.zeros(3))
        self.register_buffer("sums",torch.zeros(2))
        self.register_buffer("support",torch.zeros(agents,actions,2,dtype=torch.bool))
        for head in (self.mixture,self.log_amount):
            nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
        nn.init.constant_(self.gate[-1].bias,2.)

    @torch.no_grad()
    def observe(self,actions,reward):
        classes=(reward>0).long()+2*(reward<0).long()
        self.counts.mul_(.99).add_(torch.bincount(classes,minlength=3))
        self.sums.mul_(.99).add_(torch.stack((reward.clamp_min(0).sum(),(-reward).clamp_min(0).sum())))
        for j in range(2):
            positive=actions[classes==j+1]
            if len(positive):self.support[...,j].scatter_(1,positive.T,True)

    def parts(self,state,obs):
        z=self.state(state)
        counts=self.counts
        raw=torch.cat((counts[:1],counts[1:].repeat_interleave(self.rank)/self.rank))
        logits=self.mixture(z)+raw.clamp_min(1e-30).log()
        # A zero-event history has a single no-reward component.
        if not bool(counts.sum()):
            raw=raw.clone();raw[0]=1
        w=logits.masked_fill(raw==0,-torch.inf).softmax(-1)[:,1:].reshape(-1,2,self.rank)
        mag=(F.softplus(self.log_amount(z).reshape(-1,2,self.rank))/math.log(2)
             *(self.sums/self.counts[1:].clamp_min(1e-12))[None,:,None])
        gate=self.gate(obs).reshape(len(obs),self.n,self.k,2,self.rank).sigmoid()
        gate=gate*self.support[None,...,None]
        return w,mag,gate

    def chosen(self,gates,actions):
        return gates.gather(2,actions[:,:,None,None,None].expand(-1,-1,1,2,self.rank)).squeeze(2)

    def event_values(self,state,obs,actions):
        w,mag,gate=self.parts(state,obs)
        coeff=w*self.chosen(gate,actions).prod(1)
        prob=coeff.sum(-1)
        conditional=(coeff*mag).sum(-1)/prob.clamp_min(1e-30)
        complete=torch.cat(((1-prob.sum(-1,keepdim=True)).clamp_min(0),prob),-1)
        return complete,conditional

    def joint(self,state,obs,actions):
        w,mag,gate=self.parts(state,obs)
        terms=(w*mag*self.chosen(gate,actions).prod(1)).sum(-1)
        return terms[:,0]-terms[:,1]

    def expectations(self,state,obs,actions,probs):
        w,mag,gate=self.parts(state,obs)
        taken=self.chosen(gate,actions)
        avg=(probs[...,None,None]*gate).sum(2)
        one=torch.ones_like(avg[:,:1])
        left=torch.cat((one,avg[:,:-1].cumprod(1)),1)
        right=torch.cat((avg[:,1:].flip((1,)).cumprod(1).flip((1,)),one),1)
        signed=w*mag*w.new_tensor([1.,-1.])[None,:,None]
        marginal=(signed[:,None]*taken*left*right).sum((-1,-2))
        executed=(signed*taken.prod(1)).sum((-1,-2))
        return marginal,executed

    def balanced_loss(self,state,obs,actions,raw):
        labels=(raw>0).long()+2*(raw<0).long()
        probability,amount=self.event_values(state,obs,actions)
        # Each present class has equal minibatch frequency. Score its case-control
        # likelihood using the natural class prior measured before oversampling.
        logits=(probability.clamp_min(1e-30).log()-self.counts.clamp_min(1e-30).log())
        event_loss=F.cross_entropy(logits.masked_fill(self.counts==0,-torch.inf),labels)
        for j in range(2):
            at=labels==j+1
            if bool(at.any()):
                reference=(self.sums[j]/self.counts[j+1]).clamp_min(1e-12)
                event_loss=event_loss+((amount[at,j]-raw[at].abs())/reference).square().mean()
        return event_loss

class HurdleMarginal(OutcomeMarginal):
    def __init__(self,mac,scheme,logger,args):
        super().__init__(mac,scheme,logger,args)
        with torch.random.fork_rng(devices=[]):
            self.predictor=HurdleReward(scheme["state"]["vshape"],scheme["obs"]["vshape"],
                                       args.n_agents,args.n_actions).to(args.device)
        self.optimizer=torch.optim.Adam(self.predictor.parameters(),lr=args.lr_R)

    def fit_events(self,state,obs,actions,pi,raw):
        self.predictor.observe(actions,raw)
        labels=(raw>0).long()+2*(raw<0).long()
        for j,bank in enumerate(self.banks):
            at=labels==j
            bank.add(tuple(z[at] for z in (state,obs,actions,raw)))
        active=[bank for bank in self.banks if bank.size]
        if not any(bank.size for bank in self.banks[1:]):return
        for _ in range(4):
            indices=[b.draw(64,self.generator) for b in active]
            s,o,a,y=(torch.cat(parts) for parts in zip(*indices))
            loss=self.predictor.balanced_loss(s,o,a,y)
            self.optimizer.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(self.predictor.parameters(),self.args.grad_norm_)
            self.optimizer.step()
