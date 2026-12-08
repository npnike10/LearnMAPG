"""Ablate only the learned term of the outcome mixture, including its scaling."""
from outcome import MODES,OutcomeMarginal

METHOD="marginal_mappo_learned_outcome_scale_control"
MODES[METHOD]="mix"

class OutcomeControl(OutcomeMarginal):
    def prepare_agent_rewards(self,batch,rewards,mask,t_env):
        super().prepare_agent_rewards(batch,rewards,mask,t_env)
        keep=mask[...,0].bool() & batch["filled"][:,1:,0].bool()
        out=rewards.clone()
        zero=(-self.rew_ms.mean/self.rew_ms.var.sqrt() if self.args.standardise_rewards else 0.)
        out[keep]=.5*(rewards[keep]+zero)
        return out
