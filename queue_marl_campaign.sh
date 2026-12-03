#!/bin/bash
set -euo pipefail

# ──────────────────────────────────────────────────────────────────────
# Unified campaign queue script for LBF, RWARE, and Stage-Gate MMDP.
#
# Usage:
#   ./queue_marl_campaign.sh [mode]
#   ./queue_marl_campaign.sh <env_preset> [mode]
#
# Arguments:
#   env_preset: lbf | rware | stage_gate_mmdp (optional preset for ALGS/TASKS)
#   mode:       all (default) | ic-only | eng-only | first5 | second5
#
# Environment overrides:
#   ALGS=alg1,alg2           Algorithm configs (comma-separated)
#   TASKS=task1,task2         Task specs (comma-separated; can mix LBF, RWARE, StageGate)
#   REPLICATES=10             Number of seed replicates
#   CAMPAIGN_SEED=<int>       Master seed for the campaign
#   RUNS_PER_JOB=1            How many runs to pack per job
#   IC_CONCURRENCY=4          Max concurrent jobs on the first partition
#   ENG_CONCURRENCY=21        Max concurrent jobs on the second partition
#   PARTITION_OVERRIDE=...    Force all jobs to a single partition
#   ACCOUNT_OVERRIDE=...      Force a specific account
#   PARTITION_CONCURRENCY=... Override concurrency for PARTITION_OVERRIDE
#   DRY_RUN=1                 Validate without submitting
# ──────────────────────────────────────────────────────────────────────

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SBATCH_FILE="${SCRIPT_DIR}/train_marl_campaign.sbatch"

ARG1="${1:-}"
ARG2="${2:-}"

if [[ "${ARG1}" =~ ^(all|ic-only|eng-only|first5|second5)$ ]]; then
  MODE="${ARG1}"
  ENV_PRESET=""
elif [[ "${ARG1}" =~ ^(lbf|rware|stage_gate_mmdp)$ ]]; then
  ENV_PRESET="${ARG1}"
  MODE="${ARG2:-all}"
elif [[ -z "${ARG1}" ]]; then
  MODE="all"
  ENV_PRESET=""
else
  echo "Usage: $0 [env_preset] [mode]  OR  $0 [mode]"
  echo "  env_preset: lbf | rware | stage_gate_mmdp (sets default ALGS/TASKS)"
  echo "  mode:       all (default) | ic-only | eng-only | first5 | second5"
  echo ""
  echo "Optional env overrides:"
  echo "  ALGS=alg1,alg2  TASKS=task1,task2  REPLICATES=10  CAMPAIGN_SEED=..."
  echo "  RUNS_PER_JOB=1  IC_CONCURRENCY=4  ENG_CONCURRENCY=21"
  echo "  PARTITION_OVERRIDE=...  ACCOUNT_OVERRIDE=...  PARTITION_CONCURRENCY=..."
  echo "  DRY_RUN=1"
  exit 1
fi

# Set default ALGS and TASKS if not provided via environment
if [[ -n "${ENV_PRESET}" ]]; then
  case "${ENV_PRESET}" in
    lbf)
      ALGS="${ALGS:-maa2c_lbf}"
      TASKS="${TASKS:-7s-30x30-7p-4f}"
      ;;
    rware)
      ALGS="${ALGS:-drmappo_rware}"
      TASKS="${TASKS:-tiny-4ag-hard,small-4ag-hard,tiny-2ag-hard,tiny-4ag}"
      ;;
    stage_gate_mmdp)
      ALGS="${ALGS:-maa2c_stage_gate_mmdp}"
      TASKS="${TASKS:-10}"
      ;;
  esac
else
  ALGS="${ALGS:-maa2c_lbf}"
  TASKS="${TASKS:-7s-30x30-7p-4f}"
fi

DRY_RUN="${DRY_RUN:-0}"
REPLICATES="${REPLICATES:-10}"
CAMPAIGN_SEED="${CAMPAIGN_SEED:-$(( (10#$(date +%s) ^ (RANDOM << 16) ^ RANDOM) & 2147483647 ))}"
RUNS_PER_JOB="${RUNS_PER_JOB:-1}"
PARTITION_OVERRIDE="${PARTITION_OVERRIDE:-}"
ACCOUNT_OVERRIDE="${ACCOUNT_OVERRIDE:-}"
PARTITION_CONCURRENCY="${PARTITION_CONCURRENCY:-}"

IC_ACCOUNT="${IC_ACCOUNT:-}"
IC_PARTITION="${IC_PARTITION:-}"
IC_CONCURRENCY="${IC_CONCURRENCY:-4}"

ENG_ACCOUNT="${ENG_ACCOUNT:-}"
ENG_PARTITION="${ENG_PARTITION:-}"
ENG_CONCURRENCY="${ENG_CONCURRENCY:-21}"

# Current known hard caps:
# - Adjust concurrency limits to match the cluster.

IC_CONCURRENCY_HARD_CAP=4
ENG_CONCURRENCY_HARD_CAP=21

# ── Validate inputs ──
if [[ ! -f "${SBATCH_FILE}" ]]; then
  echo "Could not find ${SBATCH_FILE}"
  exit 1
fi

if ! [[ "${IC_CONCURRENCY}" =~ ^[0-9]+$ && "${ENG_CONCURRENCY}" =~ ^[0-9]+$ && "${DRY_RUN}" =~ ^[0-9]+$ && "${REPLICATES}" =~ ^[1-9][0-9]*$ && "${CAMPAIGN_SEED}" =~ ^[0-9]+$ && "${RUNS_PER_JOB}" =~ ^[1-9][0-9]*$ ]]; then
  echo "IC_CONCURRENCY, ENG_CONCURRENCY, DRY_RUN, REPLICATES, CAMPAIGN_SEED, and RUNS_PER_JOB must be valid integers."
  exit 1
fi

if [[ -n "${PARTITION_CONCURRENCY}" && ! "${PARTITION_CONCURRENCY}" =~ ^[0-9]+$ ]]; then
  echo "PARTITION_CONCURRENCY must be a valid integer when provided."
  exit 1
fi

# ── Compute job counts ──
IFS=',' read -ra ALGS_ARR <<< "${ALGS}"
IFS=',' read -ra TASKS_ARR <<< "${TASKS}"
ALGO_COUNT="${#ALGS_ARR[@]}"
TASK_COUNT="${#TASKS_ARR[@]}"
RUNS_PER_REPLICATE="$((ALGO_COUNT * TASK_COUNT))"

TOTAL_RUNS="$((RUNS_PER_REPLICATE * REPLICATES))"
JOB_COUNT="$(((TOTAL_RUNS + RUNS_PER_JOB - 1) / RUNS_PER_JOB))"

if (( IC_CONCURRENCY < 1 || ENG_CONCURRENCY < 1 )); then
  echo "IC_CONCURRENCY and ENG_CONCURRENCY must be >= 1."
  exit 1
fi

if (( IC_CONCURRENCY > IC_CONCURRENCY_HARD_CAP )); then
  echo "IC_CONCURRENCY=${IC_CONCURRENCY} exceeds cap ${IC_CONCURRENCY_HARD_CAP}; clamping."
  IC_CONCURRENCY="${IC_CONCURRENCY_HARD_CAP}"
fi

if (( ENG_CONCURRENCY > ENG_CONCURRENCY_HARD_CAP )); then
  echo "ENG_CONCURRENCY=${ENG_CONCURRENCY} exceeds cap ${ENG_CONCURRENCY_HARD_CAP}; clamping."
  ENG_CONCURRENCY="${ENG_CONCURRENCY_HARD_CAP}"
fi

if [[ -n "${PARTITION_OVERRIDE}" ]]; then
  case "${PARTITION_OVERRIDE}" in
    "${IC_PARTITION}")
      ACCOUNT_OVERRIDE="${ACCOUNT_OVERRIDE:-${IC_ACCOUNT}}"
      PARTITION_CONCURRENCY="${PARTITION_CONCURRENCY:-${IC_CONCURRENCY}}"
      ;;
    "${ENG_PARTITION}")
      ACCOUNT_OVERRIDE="${ACCOUNT_OVERRIDE:-${ENG_ACCOUNT}}"
      PARTITION_CONCURRENCY="${PARTITION_CONCURRENCY:-${ENG_CONCURRENCY}}"
      ;;
    secondary)
      ACCOUNT_OVERRIDE="${ACCOUNT_OVERRIDE:-${ENG_ACCOUNT}}"
      PARTITION_CONCURRENCY="${PARTITION_CONCURRENCY:-30}"
      ;;
    *)
      if [[ -z "${ACCOUNT_OVERRIDE}" || -z "${PARTITION_CONCURRENCY}" ]]; then
        echo "Custom PARTITION_OVERRIDE requires ACCOUNT_OVERRIDE and PARTITION_CONCURRENCY."
        exit 1
      fi
      ;;
  esac
fi

if [[ -n "${PARTITION_CONCURRENCY}" ]] && (( PARTITION_CONCURRENCY < 1 )); then
  echo "PARTITION_CONCURRENCY must be >= 1."
  exit 1
fi

submit_array() {
  local account="$1"
  local partition="$2"
  local array_spec="$3"
  : "${account:?Set the selected Slurm account in local.env}"
  : "${partition:?Set the selected Slurm partition in local.env}"
  local time_args=()
  if [[ -n "${TIME_LIMIT:-}" ]]; then
    time_args+=(--time="${TIME_LIMIT}")
  fi

  export REPLICATES CAMPAIGN_SEED RUNS_PER_JOB
  export CAMPAIGN_ALGS="${ALGS}"
  export CAMPAIGN_TASKS="${TASKS}"

  # Slurm opens its output file before the batch script starts.
  mkdir -p train_sbatch_outputs
  if (( DRY_RUN == 1 )); then
    sbatch --test-only --account="${account}" --partition="${partition}" "${time_args[@]}" --array="${array_spec}" --export=ALL "${SBATCH_FILE}"
  else
    sbatch --parsable --account="${account}" --partition="${partition}" "${time_args[@]}" --array="${array_spec}" --export=ALL "${SBATCH_FILE}"
  fi
}

ids_to_array_spec() {
  local concurrency="$1"
  shift
  local ids=("$@")
  local csv
  csv="$(IFS=,; echo "${ids[*]}")"
  echo "${csv}%${concurrency}"
}

if [[ -n "${PARTITION_OVERRIDE}" ]]; then
  array_spec="0-$((JOB_COUNT - 1))%${PARTITION_CONCURRENCY}"
  result="$(submit_array "${ACCOUNT_OVERRIDE}" "${PARTITION_OVERRIDE}" "${array_spec}")"
  echo "Submitted full campaign to ${PARTITION_OVERRIDE}: ${result} (array ${array_spec}, account=${ACCOUNT_OVERRIDE}, replicates=${REPLICATES}, campaign_seed=${CAMPAIGN_SEED}, runs_per_job=${RUNS_PER_JOB})"
  echo "  algs=${ALGS}, tasks=${TASKS}"
  exit 0
fi

case "${MODE}" in
  all)
    IC_IDS=()
    ENG_IDS=()

    if (( JOB_COUNT == 1 )); then
      if (( IC_CONCURRENCY >= ENG_CONCURRENCY )); then
        IC_IDS+=(0)
      else
        ENG_IDS+=(0)
      fi
    else
      total_concurrency="$((IC_CONCURRENCY + ENG_CONCURRENCY))"
      ic_target_jobs="$(( (JOB_COUNT * IC_CONCURRENCY + total_concurrency / 2) / total_concurrency ))"

      if (( ic_target_jobs < 1 )); then
        ic_target_jobs=1
      fi
      if (( ic_target_jobs > JOB_COUNT - 1 )); then
        ic_target_jobs="$((JOB_COUNT - 1))"
      fi

      prev_bucket=0
      for ((i=0; i<JOB_COUNT; i++)); do
        bucket="$(( ((i + 1) * ic_target_jobs) / JOB_COUNT ))"
        if (( bucket > prev_bucket )); then
          IC_IDS+=("${i}")
          prev_bucket="${bucket}"
        else
          ENG_IDS+=("${i}")
        fi
      done
    fi

    ic_result="not submitted"
    if (( ${#IC_IDS[@]} > 0 )); then
      ic_array_spec="$(ids_to_array_spec "${IC_CONCURRENCY}" "${IC_IDS[@]}")"
      ic_result="$(submit_array "${IC_ACCOUNT}" "${IC_PARTITION}" "${ic_array_spec}")"
    fi

    eng_result="not submitted"
    if (( ${#ENG_IDS[@]} > 0 )); then
      eng_array_spec="$(ids_to_array_spec "${ENG_CONCURRENCY}" "${ENG_IDS[@]}")"
      eng_result="$(submit_array "${ENG_ACCOUNT}" "${ENG_PARTITION}" "${eng_array_spec}")"
    fi

    echo "Submitted split campaign."
    echo "  algs=${ALGS}, tasks=${TASKS}"
    echo "  replicates=${REPLICATES}, campaign_seed=${CAMPAIGN_SEED}, runs_per_job=${RUNS_PER_JOB}"
    echo "  total_runs=${TOTAL_RUNS}, total_jobs=${JOB_COUNT}"
    echo "  ${IC_PARTITION}:  ${#IC_IDS[@]} jobs, concurrency=${IC_CONCURRENCY}, result=${ic_result}"
    echo "  ${ENG_PARTITION}: ${#ENG_IDS[@]} jobs, concurrency=${ENG_CONCURRENCY}, result=${eng_result}"
    ;;
  ic-only)
    array_spec="0-$((JOB_COUNT - 1))%${IC_CONCURRENCY}"
    result="$(submit_array "${IC_ACCOUNT}" "${IC_PARTITION}" "${array_spec}")"
    echo "Submitted full campaign to ${IC_PARTITION}: ${result} (array ${array_spec}, replicates=${REPLICATES}, campaign_seed=${CAMPAIGN_SEED}, runs_per_job=${RUNS_PER_JOB})"
    echo "  algs=${ALGS}, tasks=${TASKS}"
    ;;
  eng-only)
    array_spec="0-$((JOB_COUNT - 1))%${ENG_CONCURRENCY}"
    result="$(submit_array "${ENG_ACCOUNT}" "${ENG_PARTITION}" "${array_spec}")"
    echo "Submitted full campaign to ${ENG_PARTITION}: ${result} (array ${array_spec}, replicates=${REPLICATES}, campaign_seed=${CAMPAIGN_SEED}, runs_per_job=${RUNS_PER_JOB})"
    echo "  algs=${ALGS}, tasks=${TASKS}"
    ;;
  first5)
    if (( RUNS_PER_JOB != 1 )); then
      echo "first5 mode requires RUNS_PER_JOB=1 to avoid boundary overlap."
      exit 1
    fi
    first_rep_count=$((REPLICATES < 5 ? REPLICATES : 5))
    array_spec="0-$((RUNS_PER_REPLICATE * first_rep_count - 1))%${IC_CONCURRENCY}"
    result="$(submit_array "${IC_ACCOUNT}" "${IC_PARTITION}" "${array_spec}")"
    echo "Submitted first ${first_rep_count} replicates to ${IC_PARTITION}: ${result} (array ${array_spec}, campaign_seed=${CAMPAIGN_SEED})"
    echo "  algs=${ALGS}, tasks=${TASKS}"
    ;;
  second5)
    if (( RUNS_PER_JOB != 1 )); then
      echo "second5 mode requires RUNS_PER_JOB=1 to avoid boundary overlap."
      exit 1
    fi
    if (( REPLICATES <= 5 )); then
      echo "No second-5 segment available because REPLICATES=${REPLICATES}."
      exit 1
    fi
    second_rep_end=$((REPLICATES < 10 ? REPLICATES : 10))
    array_start="$((RUNS_PER_REPLICATE * 5))"
    array_end="$((RUNS_PER_REPLICATE * second_rep_end - 1))"
    array_spec="${array_start}-${array_end}%${IC_CONCURRENCY}"
    result="$(submit_array "${IC_ACCOUNT}" "${IC_PARTITION}" "${array_spec}")"
    echo "Submitted replicates 6-${second_rep_end} to ${IC_PARTITION}: ${result} (array ${array_spec}, campaign_seed=${CAMPAIGN_SEED})"
    echo "  algs=${ALGS}, tasks=${TASKS}"
    ;;
  *)
    echo "Usage: $0 [env_preset] [mode]  OR  $0 [mode]"
    exit 1
    ;;
esac
