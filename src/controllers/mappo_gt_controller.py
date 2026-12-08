"""Record the masked categorical policy used to collect each PPO transition."""
import torch
from torch.distributions import Categorical

from controllers.basic_controller import BasicMAC


class GroundTruthMAPPOMAC(BasicMAC):
    read_collection_policy = False

    def forward(self, ep_batch, t, test_mode=False):
        if self.read_collection_policy:
            return ep_batch["behavior_probs"][:, t].detach()
        return super().forward(ep_batch, t, test_mode)

    @torch.no_grad()
    def select_actions(self, ep_batch, t_ep, t_env, bs=slice(None), test_mode=False):
        if test_mode:
            return super().select_actions(ep_batch, t_ep, t_env, bs, test_mode)
        # soft_policies samples this categorical after BasicMAC masks the logits.
        probs = self.forward(ep_batch, t_ep)[bs]
        distribution = Categorical(probs=probs)
        ep_batch.update({"behavior_probs": distribution.probs.detach()}, bs=bs, ts=t_ep,
                        mark_filled=False)
        return distribution.sample()
