"""Run one learned marginal MAPPO experiment and save its Sacred and W&B records."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

source=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=source.parents[1],
                        help="LearnMAPG checkout to train with (defaults to this checkout)")
    parser.add_argument("--directory",type=Path,required=True,help="New output directory for this seed")
    parser.add_argument("--assets",type=Path,help="Study directory containing inputs for checkpoint and transfer variants")
    parser.add_argument("--method", required=True,
                        help="Recorded method suffix, e.g. residual_product, outcome_mix or transfer_pure_gru")
    parser.add_argument("--task",required=True,help="LBF task, e.g. 7s-30x30-7p-4f")
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--steps",type=int,required=True,help="Total environment training steps")
    parser.add_argument("--cuda-device",type=int,help="Use this CUDA device. Omitting it uses CPU.")
    args=parser.parse_args()
    repo=args.repo.resolve();dest=args.directory.resolve()
    revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if args.steps<=0 or not args.task or not args.method:parser.error("A positive budget, task and method are required")
    if dest.exists():parser.error("The output directory already exists")
    method=args.method.removeprefix("marginal_mappo_learned_")
    warm=method.startswith("capacity3m_") or "_capacity3m_" in method
    target_fork=method.startswith("refined5m_")
    six=method.startswith("fixed6m_")
    late=method.startswith("late9m_")
    extra=(warm or target_fork or six or late or method.startswith(("transfer_","actor_init_")) or "_source_" in method or "_calibrated_" in method)
    if extra and (args.assets is None or not (args.assets/"inputs").is_dir()):
        parser.error("This method requires its recorded inputs through --assets")
    dest.mkdir(parents=True)
    config=dict(task=args.task,method="marginal_mappo_learned_"+method,seed=args.seed,budget=args.steps,
                cuda=args.cuda_device is not None,gpu=args.cuda_device or 0,base_commit=revision,
                source_sha256=hashlib.sha256((source/"reward.py").read_bytes()).hexdigest())
    if warm:config["warmup"]=True
    if target_fork:config["target_fork"]=True
    if six:config["switch6m"]=True
    if late:
        base=args.assets.resolve()/"inputs/late9m"/args.task/str(args.seed)
        record=json.loads((base/"source.json").read_text())
        config.update(late9m=True,resume=str(base/str(record["step"])))
    (dest/"request.json").write_text(json.dumps(config,indent=2)+"\n")
    (dest/"attempt-1.json").write_text(json.dumps(config,indent=2)+"\n")
    env=dict(os.environ,OVERNIGHT_REPO=str(repo),OVERNIGHT_ROOT=str(args.assets.resolve() if args.assets else dest),
             CUDA_VISIBLE_DEVICES=str(args.cuda_device) if args.cuda_device is not None else "",
             OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",WANDB_SILENT="true")
    subprocess.run([sys.executable,"-u",str(source/"entry.py")],cwd=dest,env=env,check=True)

if __name__=="__main__":main()
