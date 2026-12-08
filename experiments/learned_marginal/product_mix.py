"""Half observed team reward and half exact marginal of the fitted product model."""
from reward import MODES, OvernightMarginal

METHOD = "marginal_mappo_learned_product_mix"
MODES[METHOD] = ("product", "pure")


class ProductMix(OvernightMarginal):
    def prepare_agent_rewards(self, batch, rewards, mask, t_env):
        marginal = super().prepare_agent_rewards(batch, rewards, mask, t_env)
        return .5 * (rewards + marginal)
