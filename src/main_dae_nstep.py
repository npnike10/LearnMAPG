"""Run oracle n-step MAPPO with the standard Sacred/PPO loop."""
from pathlib import Path
import runpy

import torch
from torch.distributions import Categorical

import run
from components.episode_buffer import ReplayBuffer
from controllers.basic_controller import BasicMAC
from runners.parallel_runner import ParallelRunner
from learners.dae_nstep_mappo_gt import DAENStepMAPPOGTLearner, DifferenceGTLearner, MarginalGTLearner


class CollectionMAC(BasicMAC):
    read_collection_policy = False

    def forward(self, ep_batch, t, test_mode=False):
        if self.read_collection_policy:
            return ep_batch["behavior_probs"][:, t].detach()
        return super().forward(ep_batch, t, test_mode=test_mode)

    def __init__(self, scheme, groups, args):
        super().__init__(scheme, groups, args)
        if args.action_selector != "soft_policies" or not args.mask_before_softmax:
            raise ValueError("CollectionMAC records the masked soft_policies categorical.")

    @torch.no_grad()
    def select_actions(self, ep_batch, t_ep, t_env, bs=slice(None), test_mode=False, uniforms=None):
        probs = self.forward(ep_batch, t_ep, test_mode=test_mode)[bs]
        legal = ep_batch["avail_actions"][bs, t_ep].bool()
        distribution = Categorical(probs=probs.masked_fill(~legal, 0))
        if uniforms is not None:
            cdf = distribution.probs.double().cumsum(-1)
            return (uniforms.unsqueeze(-1) >= cdf / cdf[..., -1:]).sum(-1)
        if not test_mode:
            ep_batch.update({"behavior_probs": distribution.probs.detach()}, bs=bs,
                            ts=t_ep, mark_filled=False)
        return distribution.sample()


class CountEvaluationEpisodes(ParallelRunner):
    def _log(self, returns, stats, prefix):
        if prefix == "test_":
            self.logger.log_stat("test_episode_count", len(returns), self.t_env)
        return super()._log(returns, stats, prefix)


class PolicyBuffer(ReplayBuffer):
    def __init__(self, scheme, groups, *args, **kwargs):
        scheme["behavior_probs"] = {"group": "agents", "vshape": scheme["avail_actions"]["vshape"]}
        super().__init__(scheme, groups, *args, **kwargs)


def main(learner_wrapper=None):
    run.ReplayBuffer = PolicyBuffer
    run.mac_REGISTRY = dict(run.mac_REGISTRY, collection_mac=CollectionMAC)
    run.le_REGISTRY = dict(run.le_REGISTRY, dae_nstep_mappo_gt=DAENStepMAPPOGTLearner,
                           marginal_mappo_gt=MarginalGTLearner, drmappo_gt=DifferenceGTLearner)
    if learner_wrapper is not None:
        run.le_REGISTRY = {k: learner_wrapper(v) for k, v in run.le_REGISTRY.items()}
    runpy.run_path(str(Path(__file__).with_name("main.py")), run_name="__main__")


if __name__ == "__main__":
    run.r_REGISTRY = dict(run.r_REGISTRY, parallel=CountEvaluationEpisodes)
    main()
