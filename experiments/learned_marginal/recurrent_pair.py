"""One matched comparison using the published June DRMAPPO actor/PPO configuration."""
from reward import MODES, OvernightMarginal

RESIDUAL = "marginal_mappo_learned_residual_product_recurrent"
CONTROL = "marginal_mappo_learned_recurrent_vanilla_control"
ADAPTIVE = "marginal_mappo_learned_adaptive_product_recurrent"
FEEDFORWARD_CONTROL = "marginal_mappo_learned_feedforward_vanilla_control"
MODES[RESIDUAL] = ("product", "residual")
MODES[CONTROL] = ("product", "residual")
MODES[ADAPTIVE] = ("product", "adaptive")
MODES[FEEDFORWARD_CONTROL] = ("product", "residual")

class RecurrentPair(OvernightMarginal):
    def prepare_agent_rewards(self,batch,rewards,mask,t_env):
        proposed = super().prepare_agent_rewards(batch,rewards,mask,t_env)
        return rewards if self.args.name in (CONTROL,FEEDFORWARD_CONTROL) else proposed
