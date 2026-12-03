#!/bin/bash
#SBATCH --time=03:55:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=11
#SBATCH --gpus-per-task=1
#SBATCH --mem=30G
#SBATCH --job-name="marl-campaign"
#SBATCH --output=train_sbatch_outputs/marl-campaign.o%A_%a

# IMPORTANT: set -u must come AFTER conda activation to avoid unbound
# variable errors inside conda's activate script.
set -eo pipefail

# Submit from an activated training environment, or set MARL_CONDA_ENV.
if [[ -n "${MARL_CONDA_ENV:-}" ]]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${MARL_CONDA_ENV}"
fi
set -u

# W&B uses the submitting user's environment or its saved login.

# ── Algorithms and Tasks lists ──
# Can be overridden via CAMPAIGN_ALGS / CAMPAIGN_TASKS env vars (comma-separated),
# or edited directly in this file as arrays.
if [[ -n "${CAMPAIGN_ALGS:-}" ]]; then
  IFS=',' read -ra ALGS <<< "${CAMPAIGN_ALGS}"
else
  ALGS=(
    maa2c_lbf
  )
fi

if [[ -n "${CAMPAIGN_TASKS:-}" ]]; then
  IFS=',' read -ra TASKS <<< "${CAMPAIGN_TASKS}"
else
  TASKS=(
    7s-30x30-7p-4f
  )
fi

ARRAY_TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
REPLICATES="${REPLICATES:-10}"
CAMPAIGN_SEED="${CAMPAIGN_SEED:-123456789}"
RUNS_PER_JOB="${RUNS_PER_JOB:-1}"

if ! [[ "$ARRAY_TASK_ID" =~ ^[0-9]+$ && "$REPLICATES" =~ ^[1-9][0-9]*$ && "$CAMPAIGN_SEED" =~ ^[0-9]+$ && "$RUNS_PER_JOB" =~ ^[1-9][0-9]*$ ]]; then
  echo "SLURM_ARRAY_TASK_ID must be non-negative; REPLICATES and RUNS_PER_JOB must be >=1; CAMPAIGN_SEED must be non-negative."
  exit 1
fi

N_ALGS="${#ALGS[@]}"
N_TASKS="${#TASKS[@]}"
RUNS_PER_REPLICATE="$((N_ALGS * N_TASKS))"
TOTAL_COMBINATIONS="$((RUNS_PER_REPLICATE * REPLICATES))"
JOB_COUNT="$(((TOTAL_COMBINATIONS + RUNS_PER_JOB - 1) / RUNS_PER_JOB))"

if (( ARRAY_TASK_ID < 0 || ARRAY_TASK_ID >= JOB_COUNT )); then
  echo "SLURM_ARRAY_TASK_ID=${ARRAY_TASK_ID} is out of range for this packing setup (0..$((JOB_COUNT - 1)))."
  exit 1
fi

JOB_START_INDEX="$((ARRAY_TASK_ID * RUNS_PER_JOB))"
JOB_END_INDEX="$((JOB_START_INDEX + RUNS_PER_JOB))"
if (( JOB_END_INDEX > TOTAL_COMBINATIONS )); then
  JOB_END_INDEX="${TOTAL_COMBINATIONS}"
fi

if command -v scontrol >/dev/null 2>&1; then
  packed_name="marl-campaign-pack-${JOB_START_INDEX}-$((JOB_END_INDEX - 1))"
  if ! scontrol update JobId="${SLURM_JOB_ID}" JobName="${packed_name}" >/dev/null; then
    echo "Warning: could not set packed job name to ${packed_name}"
  fi
fi

echo "Packed launch: array_task_id=${ARRAY_TASK_ID} runs_per_job=${RUNS_PER_JOB} run_index_range=[${JOB_START_INDEX},$((JOB_END_INDEX - 1))] total_runs=${TOTAL_COMBINATIONS}"
echo "campaign_seed=${CAMPAIGN_SEED} replicates=${REPLICATES}"
echo "algs=(${ALGS[*]}) tasks=(${TASKS[*]})"

declare -a RUN_PIDS=()
declare -a RUN_TAGS=()

launch_run() {
  local global_index="$1"
  local replicate_idx within_replicate run_seed task_idx alg_idx
  local alg_config raw_task env_type task_spec
  local env_key run_tag run_output_dir run_output_file n_agents

  replicate_idx="$((global_index / RUNS_PER_REPLICATE))"
  within_replicate="$((global_index % RUNS_PER_REPLICATE))"
  run_seed="$(( (CAMPAIGN_SEED + (replicate_idx + 1) * 104729) % 2147483646 + 1 ))"

  task_idx="$((within_replicate / N_ALGS))"
  alg_idx="$((within_replicate % N_ALGS))"

  alg_config="${ALGS[$alg_idx]}"
  raw_task="${TASKS[$task_idx]}"

  # Detect environment type per-task so the tasks list can mix LBF, RWARE, and Stage-Gate MMDP:
  if [[ "${raw_task}" =~ ^lbf:(.*) ]]; then
    env_type="lbf"
    task_spec="${BASH_REMATCH[1]}"
  elif [[ "${raw_task}" =~ ^(rware|warehouse):(.*) ]]; then
    env_type="rware"
    task_spec="${BASH_REMATCH[2]}"
  elif [[ "${raw_task}" =~ ^(stage_gate|stage_gate_mmdp|sg):(.*) ]]; then
    env_type="stage_gate_mmdp"
    task_spec="${BASH_REMATCH[2]}"
  elif [[ "${raw_task}" =~ ^[0-9]+$ || "${raw_task}" =~ ^[0-9]+ag$ || "${raw_task}" =~ stage_gate ]]; then
    env_type="stage_gate_mmdp"
    task_spec="${raw_task}"
  elif [[ "${raw_task}" =~ (tiny|small|medium|large) || "${raw_task}" =~ ^rware- ]]; then
    env_type="rware"
    task_spec="${raw_task}"
  elif [[ -n "${CAMPAIGN_ENV_TYPE:-}" ]]; then
    env_type="${CAMPAIGN_ENV_TYPE}"
    task_spec="${raw_task}"
  else
    # Default to LBF (e.g. 7s-30x30-7p-4f)
    env_type="lbf"
    task_spec="${raw_task}"
  fi

  case "${env_type}" in
    lbf)
      local env_key="lbforaging:Foraging-${task_spec}-v3"
      local wandb_name="${alg_config}-lbf-${task_spec}-final"
      run_tag="${alg_config}-${task_spec}-seed${run_seed}"
      run_output_dir="train_sbatch_outputs/${alg_config}/${task_spec}"
      run_output_file="${run_output_dir}/${run_tag}.o${SLURM_JOB_ID}"

      mkdir -p "${run_output_dir}"
      (
        exec > >(tee -a "${run_output_file}") 2>&1
        export WANDB_NAME="${wandb_name}"
        echo "Launching ${run_tag} global_index=${global_index}/${TOTAL_COMBINATIONS} replicate=$((replicate_idx + 1))/${REPLICATES} array_task_id=${ARRAY_TASK_ID}"
        echo "log_file=${run_output_file}"
        echo "wandb_name=${wandb_name}"
        echo "config=${alg_config} env=${env_key} seed=${run_seed} campaign_seed=${CAMPAIGN_SEED}"
        python3 src/main.py \
          --config="${alg_config}" \
          --env-config=gymma \
          with \
          env_args.time_limit=50 \
          env_args.key="${env_key}" \
          seed="${run_seed}"
      ) &
      ;;
    rware)
      local env_key="rware:rware-${task_spec}-v2"
      local wandb_name="${alg_config}-rware-${task_spec}-final"
      run_tag="${alg_config}-${task_spec}-seed${run_seed}"
      run_output_dir="train_sbatch_outputs/${alg_config}/${task_spec}"
      run_output_file="${run_output_dir}/${run_tag}.o${SLURM_JOB_ID}"

      mkdir -p "${run_output_dir}"
      (
        exec > >(tee -a "${run_output_file}") 2>&1
        export WANDB_NAME="${wandb_name}"
        echo "Launching ${run_tag} global_index=${global_index}/${TOTAL_COMBINATIONS} replicate=$((replicate_idx + 1))/${REPLICATES} array_task_id=${ARRAY_TASK_ID}"
        echo "log_file=${run_output_file}"
        echo "wandb_name=${wandb_name}"
        echo "config=${alg_config} env=${env_key} seed=${run_seed} campaign_seed=${CAMPAIGN_SEED}"
        python3 src/main.py \
          --config="${alg_config}" \
          --env-config=gymma \
          with \
          env_args.time_limit=500 \
          env_args.key="${env_key}" \
          seed="${run_seed}"
      ) &
      ;;
    stage_gate_mmdp)
      n_agents="${task_spec//[^0-9]/}"
      if [[ -z "${n_agents}" ]]; then
        n_agents=10
      fi
      local t_max=1550000 test_interval=25000
      if [[ "${n_agents}" == 16 || "${n_agents}" == 18 || "${n_agents}" == 20 ]]; then
        t_max=3050000
        test_interval=50000
      fi
      local wandb_name="${alg_config}-stage_gate_mmdp-${n_agents}ag-final"
      run_tag="${alg_config}-stage_gate_mmdp-${n_agents}ag-seed${run_seed}"
      run_output_dir="train_sbatch_outputs/${alg_config}/stage_gate_mmdp-${n_agents}ag"
      run_output_file="${run_output_dir}/${run_tag}.o${SLURM_JOB_ID}"

      mkdir -p "${run_output_dir}"
      (
        exec > >(tee -a "${run_output_file}") 2>&1
        export WANDB_NAME="${wandb_name}"
        echo "Launching ${run_tag} global_index=${global_index}/${TOTAL_COMBINATIONS} replicate=$((replicate_idx + 1))/${REPLICATES} array_task_id=${ARRAY_TASK_ID}"
        echo "log_file=${run_output_file}"
        echo "wandb_name=${wandb_name}"
        echo "config=${alg_config} env=stage_gate_mmdp n_agents=${n_agents} seed=${run_seed} campaign_seed=${CAMPAIGN_SEED}"
        python3 src/main.py \
          --config="${alg_config}" \
          --env-config=stage_gate_mmdp \
          with \
          env_args.time_limit=50 \
          env_args.n_agents="${n_agents}" \
          t_max="${t_max}" \
          test_interval="${test_interval}" \
          seed="${run_seed}"
      ) &
      ;;
    *)
      echo "Unknown environment type for task ${raw_task}: ${env_type}"
      exit 1
      ;;
  esac

  RUN_PIDS+=("$!")
  RUN_TAGS+=("${run_tag}")
}

for ((global_index=JOB_START_INDEX; global_index<JOB_END_INDEX; global_index++)); do
  launch_run "${global_index}"
done

failed=0
for i in "${!RUN_PIDS[@]}"; do
  pid="${RUN_PIDS[$i]}"
  tag="${RUN_TAGS[$i]}"
  if ! wait "${pid}"; then
    echo "Run failed: ${tag} (pid=${pid})"
    failed=1
  else
    echo "Run finished: ${tag} (pid=${pid})"
  fi
done

if (( failed != 0 )); then
  echo "At least one packed run failed in this job."
  exit 1
fi
