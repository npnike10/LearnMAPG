# Source only inside the printed subshell. Keep credentials out of generated files.
tree=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P) || return 1
main=$(dirname -- "$(dirname -- "$tree")")
state="$main/results/tuning/workspaces/${tree##*/}"
exec 8< "$state/lock" && flock -sn 8 || { echo "Workspace busy or missing" >&2; return 1; }
cd -- "$main" && source ./local.env && source "$state/review.env" || return 1
if [[ ${WANDB_ENTITY:-} != "$TUNING_ENTITY" || ${WANDB_PROJECT:-Marginal-Rewards} != Marginal-Rewards ]]; then
    echo "Check WANDB_ENTITY and WANDB_PROJECT in $main/local.env" >&2
    return 1
fi
export TUNING_WORKSPACE="$state" CFG="$state/sweep.yaml" WANDB_DIR="$main"
export TUNING_BEST_PARAMS="$main/results/tuning/best_params.json"
export TUNING_JOURNAL_DIR="$main/results/tuning"
export PYTHONDONTWRITEBYTECODE=1 WANDB_ENTITY WANDB_PROJECT=Marginal-Rewards
unset PYTHONPATH
source "$TUNING_VENV/bin/activate" && cd -- "$tree" || return 1
if [[ $(git rev-parse HEAD) != "$TUNING_REVISION" || $(readlink results) != "$main/results" ]] ||
   ! git diff --quiet HEAD -- || ! printf '%s  %s\n' "$TUNING_CONFIG_HASH" "$CFG" | sha256sum --check --status; then
    echo "Workspace revision, results link or reviewed YAML changed. Stop and review." >&2
    return 1
fi
if [[ ${1:-} == agent-* ]]; then
    [[ $1 =~ ^agent-[0-9]+$ ]] || return 1
    source "$state/$1.env" || return 1
    exec 9>> "$state/$1.lock" && flock -n 9 || { echo "Agent already active" >&2; return 1; }
    if [[ ${CUDA_VISIBLE_DEVICES:-} =~ ^[0-9]+$ ]]; then
        python -c 'import torch, sys; torch.cuda.is_available() or sys.exit("Selected GPU unavailable")' || return 1
    fi
fi
