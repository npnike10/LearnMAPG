#!/usr/bin/env bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
arm=$1
seed=$2
alg=learnmaa2c_gt_micro_lbf
extra=()
case "$arm" in
  constrained) extra+=(gep_alignment=strict_with_tie_breaking);;
  unconstrained) ;;
  vanilla) alg=maa2c_lbf;;
  *) exit 2;;
esac
python src/main.py --config="$alg" --env-config=micro_lbf_navigation with \
  seed="$seed" name="navigation_${arm}" t_max=250000 test_initial=True test_final=True \
  test_interval=50000 test_nepisode=100 learner_log_interval=1 save_model=False \
  pg_diagnostics_enabled=False use_cuda=False use_wandb=False "${extra[@]}"
