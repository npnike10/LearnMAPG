"""Matched difference-reward comparison using the same fitted product team reward."""
import torch
from reward import MODES,OvernightMarginal

METHOD="marginal_mappo_learned_matched_dr_control"
MODES[METHOD]=("product","residual")

def focal_average(model,state,obs,actions,pi):
    weight,gates=model.components(state,obs)
    taken=model.selected(gates,actions)
    expectation=(gates*pi[...,None]).sum(2)
    one=torch.ones_like(taken[:,:1])
    left=torch.cat((one,taken[:,:-1].cumprod(1)),1)
    right=torch.cat((taken[:,1:].flip((1,)).cumprod(1).flip((1,)),one),1)
    return (weight[:,None]*expectation*left*right).sum(-1)

class DifferenceControl(OvernightMarginal):
    def prepare_agent_rewards(self,batch,rewards,mask,t_env):
        keep=mask[...,0].bool() & batch["filled"][:,1:,0].bool()
        state=batch["state"][:,:-1][keep]
        obs=batch["obs"][:,:-1][keep]
        acts=batch["actions"][:,:-1,:,0][keep]
        pi=batch["behavior_probs"][:,:-1][keep]
        team=batch["reward"][:,:-1,0][keep]
        sd=self.rew_ms.var.sqrt() if self.args.standardise_rewards else 1.
        # The raw difference cancels reward centering, including at a legacy
        # bootstrap row that has no following transition to score.
        result=(batch["reward"][:,:-1]/sd).expand_as(rewards).clone()
        if not len(team):return result
        with torch.no_grad():
            baseline=focal_average(self.predictor,state,obs,acts,pi)
            result[keep]=(team[:,None]-baseline)/sd
            if t_env-self.log_stats_t>=self.args.learner_log_interval:
                executed=self.predictor.joint(state,obs,acts)
                self.logger.log_stat("prefit_executed_reward_rmse",(executed-team).square().mean().sqrt().item(),t_env)
                self.logger.log_stat("reward_event_buffer_size",self.banks[1].size,t_env)
        self.fit(state,obs,acts,team)
        return result
