#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Usage:
#   bash benchmark/run_llama_card.sh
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
#   DRAFT_MODEL=Llama-3.2-1B-Instruct
#   TARGET_MODEL=Llama-3.1-8B-Instruct
#   NUM_SAMPLES_PER_TASK=1
#   EXP_NAME=llama-CARD

GPUS="${GPUS:-0,1}"
NPROC="${NPROC:-2}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-12345}"
MAX_TOKENS="${MAX_TOKENS:-512}"
MT_MAX_TOKENS="${MT_MAX_TOKENS:-2048}"
NODES_PER_LAYER="${NODES_PER_LAYER:-40}"
COMMUNICATION_RATIO="${COMMUNICATION_RATIO:-2}"
ENABLE_THINKING="${ENABLE_THINKING:-false}"
DRAFT_MODEL="${DRAFT_MODEL:-${DRAFT_MODELS:-Llama-3.2-1B-Instruct}}"
TARGET_MODEL="${TARGET_MODEL:-Llama-3.1-8B-Instruct}"
NUM_SAMPLES_PER_TASK="${NUM_SAMPLES_PER_TASK:-1}"
EXP_NAME="${EXP_NAME:-llama-CARD}"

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

  echo "[Llama-CARD] running ${task}"
  CUDA_VISIBLE_DEVICES="${GPUS}" torchrun \
    --nproc_per_node="${NPROC}" \
    --nnodes=1 \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    "${task}" \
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
