"""Run an isolated Sacred observer while retaining the repository's PPO and runner."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys

src = Path(os.environ["OVERNIGHT_REPO"]).resolve()/"src"
sys.path.insert(0, str(src))
import torch
from sacred.observers import FileStorageObserver
from learners import marginal_mappo_learned
from reward import OvernightMarginal

if __name__ == "__main__":
    settings = json.loads((Path.cwd()/"request.json").read_text())
    if settings["cuda"] and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA but the device is unavailable")
    if not settings["cuda"]:
        torch.set_num_threads(1)
    create = FileStorageObserver.create
    FileStorageObserver.create = staticmethod(lambda unused, **kw: create(str(Path.cwd()/"sacred"), **kw))
    paired = settings["method"] in ("marginal_mappo_learned_residual_product_recurrent",
                                     "marginal_mappo_learned_adaptive_product_recurrent",
                                     "marginal_mappo_learned_recurrent_vanilla_control")
    if paired or settings["method"]=="marginal_mappo_learned_feedforward_vanilla_control":
        from recurrent_pair import RecurrentPair
        learner_class = RecurrentPair
    elif settings["method"]=="marginal_mappo_learned_outcome_scale_control":
        from outcome_control import OutcomeControl
        learner_class = OutcomeControl
    elif settings["method"].startswith("marginal_mappo_learned_outcome_"):
        from outcome import OutcomeMarginal
        learner_class = OutcomeMarginal
    elif settings["method"]=="marginal_mappo_learned_capacity3m_vanilla_control":
        from capacity_fork import CapacityVanilla
        learner_class = CapacityVanilla
    elif settings["method"].startswith("marginal_mappo_learned_capacity3m_"):
        from capacity_fork import CapacityFork
        learner_class = CapacityFork
    elif settings["method"].startswith("marginal_mappo_learned_transfer_"):
        from capacity_fork import TransferFork
        learner_class = TransferFork
    elif settings["method"].startswith("marginal_mappo_learned_forest_"):
        from forest_learner import ForestMarginal
        learner_class = ForestMarginal
    elif settings["method"].startswith("marginal_mappo_learned_block_"):
        from block_learner import BlockMarginal
        learner_class = BlockMarginal
    elif settings["method"].startswith("marginal_mappo_learned_refined5m_"):
        from refined_fork import RefinedFork
        learner_class = RefinedFork
    elif settings["method"]=="marginal_mappo_learned_matched_dr_control":
        from difference_control import DifferenceControl
        learner_class = DifferenceControl
    elif settings["method"]=="marginal_mappo_learned_product_mix":
        from product_mix import ProductMix
        learner_class = ProductMix
    elif settings["method"].startswith("marginal_mappo_learned_hurdle_"):
        from hurdle import HurdleMarginal
        learner_class = HurdleMarginal
    elif settings["method"].startswith("marginal_mappo_learned_late9m_"):
        from late_purity import LatePurity
        learner_class = LatePurity
    elif settings["method"].startswith("marginal_mappo_learned_fixed6m_"):
        from fixed_six import FixedSix
        learner_class = FixedSix
    elif settings["method"].startswith("marginal_mappo_learned_actor_init_"):
        from actor_prior import ActorPrior
        learner_class = ActorPrior
    else:
        learner_class = OvernightMarginal
    marginal_mappo_learned.MarginalMAPPOLearnedLearner = learner_class
    files = {Path(__file__),Path(__file__).with_name("reward.py"),Path(sys.modules[learner_class.__module__].__file__)}
    if learner_class.__name__=="ForestMarginal":files.add(Path(__file__).with_name("forest.py"))
    if learner_class.__name__ in ("OutcomeControl","HurdleMarginal","ActorPrior"):files.add(Path(__file__).with_name("outcome.py"))
    if learner_class.__name__ in ("BlockMarginal","RefinedFork"):
        files.update(Path(__file__).with_name(n) for n in ("block_model.py","forest_learner.py","forest.py"))
    if learner_class.__name__=="RefinedFork":files.add(Path(__file__).with_name("block_learner.py"))
    signatures = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    file = Path.cwd()/f"implementation-{len(list(Path.cwd().glob('attempt-*.json')))}.json"
    file.write_text(json.dumps(signatures,indent=2)+"\n")
    original = learner_class.train
    def train(self, batch, t_env, episode):
        result = original(self, batch, t_env, episode)
        if t_env>settings["budget"]:
            final=Path.cwd()/"results"/"models"/self.args.unique_token/str(t_env)
            final.mkdir(parents=True,exist_ok=True)
            self.save_models(final)
        if (Path.cwd()/"stop.json").exists() and self.args.t_max>=t_env:
            self.args.t_max = t_env - 1
            dest = Path.cwd()/"results"/"models"/"stopped"/str(t_env)
            dest.mkdir(parents=True, exist_ok=True)
            self.save_models(dest)
        return result
    learner_class.train = train
    sys.argv = [str(src/"main_mappo_gt.py"), "--config=marginal_mappo_learned", "--env-config=gymma", "with",
                "name=" + settings["method"], "env_args.key=lbforaging:Foraging-" + settings["task"] + "-v3",
                "env_args.time_limit=50", "seed=" + str(settings["seed"]), "t_max=" + str(settings["budget"]),
                "use_cuda=" + str(settings["cuda"]), "test_nepisode=100", "test_interval=50000",
                "test_greedy=False", "test_final=True", "use_lbf_ground_truth_reward=False",
                "save_model=True", "save_model_interval=1000000", "use_wandb=True", "wandb_mode=offline",
                "wandb_team=niket-parikh-lira", "wandb_project=DeeperDiveIntoMACA", "label=learned_marginal_gallery"]
    if settings.get("resume"):
        ckpt = Path(settings["resume"])
        sys.argv.extend(["checkpoint_path="+str(ckpt.parent), "load_step="+ckpt.name])
    elif settings.get("switch6m"):
        base=Path(os.environ["OVERNIGHT_ROOT"])/"inputs/switch6m"/settings["task"]/str(settings["seed"])
        src_step=json.loads((base/"source.json").read_text())["step"]
        sys.argv.extend(["checkpoint_path="+str(base),"load_step="+str(src_step)])
    elif settings.get("target_fork"):
        ckpt=Path(os.environ["OVERNIGHT_ROOT"])/"inputs/target-fork"/settings["task"]/str(settings["seed"])/"5000500"
        sys.argv.extend(["checkpoint_path="+str(ckpt.parent),"load_step="+ckpt.name])
    elif settings.get("warmup"):
        ckpt = Path(os.environ["OVERNIGHT_ROOT"])/"inputs/capacity/3001377"
        sys.argv.extend(["checkpoint_path="+str(ckpt.parent),"load_step="+ckpt.name])
    if settings.get("target_fork") or settings.get("switch6m") or settings.get("late9m"):
        from runners.parallel_runner import ParallelRunner
        native_runner=ParallelRunner.__init__
        if settings.get("late9m"):
            from late_purity import OFFSET
        elif settings.get("switch6m"):
            from fixed_six import OFFSET
        else:
            OFFSET=4197031
        def paired_target_runner(self,args,logger):
            seed=args.env_args["seed"];args.env_args["seed"]=seed+OFFSET
            try:return native_runner(self,args,logger)
            finally:args.env_args["seed"]=seed
        ParallelRunner.__init__=paired_target_runner
    if settings.get("resume") or settings.get("warmup") or settings.get("target_fork") or settings.get("switch6m"):
        from utils.logging import Logger
        native_wandb = Logger.setup_wandb
        def stable_group(self,cfg,team,project,mode):
            # The model source is recorded in W&B. Its machine/seed-specific path
            # and incidental restart step do not identify an experimental condition.
            normalized = dict(cfg,checkpoint_path="",load_step=0)
            native_wandb(self,normalized,team,project,mode)
            self.wandb.config.update({k:cfg[k] for k in ("checkpoint_path","load_step")},allow_val_change=True)
        Logger.setup_wandb=stable_group
    if paired:
        import yaml
        tuned = yaml.safe_load((src/"config/algs/drmappo_lbf.yaml").read_text())
        for key in ("use_rnn","hidden_dim","lr","entropy_coef","epochs","eps_clip","target_update_interval_or_tau"):
            sys.argv.append(f"{key}={tuned[key]}")
    runpy.run_path(str(src/"main_mappo_gt.py"), run_name="__main__")
