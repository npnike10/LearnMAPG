"""Bind the archived Micro-LBF protocol and this branch's MAPPO learners for one run."""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from gymnasium.envs.registration import registry
import run
import main_dae_nstep
from envs.lbforaging_custom import register_custom_lbforaging_envs


def archived_module(source, name):
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def hash_weights(model):
    h = hashlib.sha256()
    for tensor in model.state_dict().values():
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    archive = Path(os.environ.get("MICRO_PILOT_ROOT", ROOT / "results/marginal-worktree"))
    runner = archived_module(archive / "src/runners/parallel_runner.py", "runners.archived_parallel")
    env = archived_module(archive / "src/envs/micro_lbf.py", "archived_micro_lbf")
    register_custom_lbforaging_envs()
    registry["Foraging-micro-4x4-2p-1f-coop-v3"].entry_point = env.MicroLBF
    run.r_REGISTRY = dict(run.r_REGISTRY, parallel=runner.ParallelRunner)

    def record_initial_weights(learner):
        def create(mac, scheme, logger, args):
            instance = learner(mac, scheme, logger, args)
            logger.console_logger.info("Initial weights actor=%s critic=%s",
                                       hash_weights(mac.agent), hash_weights(instance.critic))
            return instance
        return create

    main_dae_nstep.main(learner_wrapper=record_initial_weights)
