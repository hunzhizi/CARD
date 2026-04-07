#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Usage:
#   bash benchmark/run_qwen3_baseline.sh
#
# Overridable env vars:
#   GPUS=0,1
#   NPROC=1
#   MASTER_ADDR=127.0.0.1
#   MASTER_PORT=12345
#   MAX_TOKENS=512
#   ENABLE_THINKING=false
#   MODEL_NAME=Qwen3-8B
#   NUM_SAMPLES_PER_TASK=5
#   EXP_NAME=qwen3-baseline
#   ORIG_DATA_DIR=../data
#   SMOKE_DATA_DIR=../data_smoke_qwen3_baseline
#   SMOKE_LINES=5
#   GSM8K_SMOKE_LINES=5

GPUS="${GPUS:-0,1}"
NPROC="${NPROC:-1}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-12345}"
MAX_TOKENS="${MAX_TOKENS:-512}"
ENABLE_THINKING="${ENABLE_THINKING:-false}"
MODEL_NAME="${MODEL_NAME:-Qwen3-32B}"
NUM_SAMPLES_PER_TASK="${NUM_SAMPLES_PER_TASK:-5}"
EXP_NAME="${EXP_NAME:-qwen3-baseline}"
ORIG_DATA_DIR="${ORIG_DATA_DIR:-../data}"
SMOKE_DATA_DIR="${SMOKE_DATA_DIR:-../data_smoke_qwen3_baseline}"
SMOKE_LINES="${SMOKE_LINES:-5}"
GSM8K_SMOKE_LINES="${GSM8K_SMOKE_LINES:-5}"

# Append model name to exp dir suffix, e.g. qwen3-baseline-Qwen3-32B.
MODEL_SUFFIX="${MODEL_NAME//\//-}"
MODEL_SUFFIX="${MODEL_SUFFIX// /-}"
EXP_NAME_WITH_MODEL="${EXP_NAME}-${MODEL_SUFFIX}"

mkdir -p "${SMOKE_DATA_DIR}"

copy_head_lines() {
  local src="$1"
  local dst="$2"
  local n="$3"
  head -n "${n}" "${src}" > "${dst}"
}

# Build a compact dataset for autoregressive speed baseline.
copy_head_lines "${ORIG_DATA_DIR}/gsm8k.jsonl" "${SMOKE_DATA_DIR}/gsm8k.jsonl" "${GSM8K_SMOKE_LINES}"
copy_head_lines "${ORIG_DATA_DIR}/humaneval.jsonl" "${SMOKE_DATA_DIR}/humaneval.jsonl" "${SMOKE_LINES}"
copy_head_lines "${ORIG_DATA_DIR}/mgsm.jsonl" "${SMOKE_DATA_DIR}/mgsm.jsonl" "${SMOKE_LINES}"
copy_head_lines "${ORIG_DATA_DIR}/mt_bench.jsonl" "${SMOKE_DATA_DIR}/mt_bench.jsonl" "${SMOKE_LINES}"
copy_head_lines "${ORIG_DATA_DIR}/mbpp.jsonl" "${SMOKE_DATA_DIR}/mbpp.jsonl" "${SMOKE_LINES}"

TASKS=(
  "eval_gsm8k.py"
  "eval_humaneval.py"
  "eval_mgsm.py"
  "eval_mt_bench.py"
  "eval_mbpp.py"
)

for task in "${TASKS[@]}"; do
  echo "[Qwen3-baseline] running ${task}"
  CUDA_VISIBLE_DEVICES="${GPUS}" torchrun \
    --nproc_per_node="${NPROC}" \
    --nnodes=1 \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    "${task}" \
    --data_path "${SMOKE_DATA_DIR}" \
    --eval_mode single_model \
    --model_name "${MODEL_NAME}" \
    --num_samples_per_task "${NUM_SAMPLES_PER_TASK}" \
    --max_tokens "${MAX_TOKENS}" \
    --enable_thinking "${ENABLE_THINKING}" \
    --exp_name "${EXP_NAME_WITH_MODEL}"
done
