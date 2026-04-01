#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Qwen3-CARD smoke test:
# - Each dataset runs on a tiny subset for fast verification.
# - GSM8K loader currently uses data[10:15], so we keep 14 lines to get exactly 4 evaluated samples.
#
# Usage:
#   bash benchmark/run_qwen3_card_smoke.sh
#
# Overridable env vars:
#   GPUS=0,1
#   NPROC=2
#   MASTER_ADDR=127.0.0.1
#   MASTER_PORT=12345
#   MAX_TOKENS=512
#   MT_MAX_TOKENS=2048
#   NODES_PER_LAYER=40
#   COMMUNICATION_RATIO=2
#   ENABLE_THINKING=false
#   DRAFT_MODEL=Qwen3-1.7B
#   TARGET_MODEL=Qwen3-8B
#   NUM_SAMPLES_PER_TASK=1
#   EXP_NAME=qwen3-CARD-smoke
#   ORIG_DATA_DIR=../data
#   SMOKE_DATA_DIR=../data_smoke_qwen3

GPUS="${GPUS:-0,1}"
NPROC="${NPROC:-2}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-12345}"
MAX_TOKENS="${MAX_TOKENS:-512}"
MT_MAX_TOKENS="${MT_MAX_TOKENS:-2048}"
NODES_PER_LAYER="${NODES_PER_LAYER:-40}"
COMMUNICATION_RATIO="${COMMUNICATION_RATIO:-2}"
ENABLE_THINKING="${ENABLE_THINKING:-false}"
DRAFT_MODEL="${DRAFT_MODEL:-${DRAFT_MODELS:-Qwen3-1.7B}}"
TARGET_MODEL="${TARGET_MODEL:-Qwen3-8B}"
NUM_SAMPLES_PER_TASK="${NUM_SAMPLES_PER_TASK:-1}"
EXP_NAME="${EXP_NAME:-qwen3-CARD-smoke}"
ORIG_DATA_DIR="${ORIG_DATA_DIR:-../data}"
SMOKE_DATA_DIR="${SMOKE_DATA_DIR:-../data_smoke_qwen3}"

mkdir -p "${SMOKE_DATA_DIR}"

copy_head_lines() {
  local src="$1"
  local dst="$2"
  local n="$3"
  head -n "${n}" "${src}" > "${dst}"
}

copy_head_lines "${ORIG_DATA_DIR}/gsm8k.jsonl" "${SMOKE_DATA_DIR}/gsm8k.jsonl" 14
copy_head_lines "${ORIG_DATA_DIR}/humaneval.jsonl" "${SMOKE_DATA_DIR}/humaneval.jsonl" 4
copy_head_lines "${ORIG_DATA_DIR}/mgsm.jsonl" "${SMOKE_DATA_DIR}/mgsm.jsonl" 4
copy_head_lines "${ORIG_DATA_DIR}/mt_bench.jsonl" "${SMOKE_DATA_DIR}/mt_bench.jsonl" 4
copy_head_lines "${ORIG_DATA_DIR}/mbpp.jsonl" "${SMOKE_DATA_DIR}/mbpp.jsonl" 4

TASKS=(
  "eval_gsm8k.py"
  "eval_humaneval.py"
  "eval_mgsm.py"
  "eval_mt_bench.py"
  "eval_mbpp.py"
)

for task in "${TASKS[@]}"; do
  task_max_tokens="${MAX_TOKENS}"
  if [[ "${task}" == "eval_mt_bench.py" ]]; then
    task_max_tokens="${MT_MAX_TOKENS}"
  fi

  echo "[Qwen3-CARD-smoke] running ${task}"
  CUDA_VISIBLE_DEVICES="${GPUS}" torchrun \
    --nproc_per_node="${NPROC}" \
    --nnodes=1 \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    "${task}" \
    --data_path "${SMOKE_DATA_DIR}" \
    --eval_mode two_model \
    --draft_models "${DRAFT_MODEL}" \
    --target_model "${TARGET_MODEL}" \
    --num_samples_per_task "${NUM_SAMPLES_PER_TASK}" \
    --max_tokens "${task_max_tokens}" \
    --nodes_per_layer "${NODES_PER_LAYER}" \
    --communication_ratio "${COMMUNICATION_RATIO}" \
    --enable_thinking "${ENABLE_THINKING}" \
    --exp_name "${EXP_NAME}"
done
