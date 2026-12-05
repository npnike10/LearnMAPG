"""Sacred entry point for marginal_mappo_gt and drmappo_gt."""
from pathlib import Path
import runpy

import run
from components.episode_buffer import ReplayBuffer
from controllers.mappo_gt_controller import GroundTruthMAPPOMAC
from learners.mappo_gt_learner import DRMAPPOGTLearner, MarginalMAPPOGTLearner


class PolicyReplayBuffer(ReplayBuffer):
    def __init__(self, scheme, groups, *args, **kwargs):
        # The standard experiment loop passes this scheme to the collector too.
        scheme["behavior_probs"] = {"group": "agents", "vshape": scheme["avail_actions"]["vshape"]}
        super().__init__(scheme, groups, *args, **kwargs)


if __name__ == "__main__":
    run.le_REGISTRY = dict(run.le_REGISTRY, marginal_mappo_gt=MarginalMAPPOGTLearner,
                           drmappo_gt=DRMAPPOGTLearner)
    run.mac_REGISTRY = dict(run.mac_REGISTRY, mappo_gt_mac=GroundTruthMAPPOMAC)
    run.ReplayBuffer = PolicyReplayBuffer
    runpy.run_path(str(Path(__file__).with_name("main.py")), run_name="__main__")
