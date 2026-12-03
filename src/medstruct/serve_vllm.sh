#!/usr/bin/env bash
set -euo pipefail

# Match nvidia-smi PCI order so GPU 0 (2GB P400) is excluded and 1,2 (2x 16GB P5000) are used
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,2}"

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
LORA_ADAPTER="${LORA_ADAPTER:-runs/lora_fp16_3b/adapter}"
QLORA_ADAPTER="${QLORA_ADAPTER:-runs/qlora_nf4_3b/adapter}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-2}"

LORA_ARGS=()
if [ -d "$LORA_ADAPTER" ]; then
  LORA_ARGS+=("extraction-lora=${LORA_ADAPTER}")
fi
if [ -d "$QLORA_ADAPTER" ]; then
  LORA_ARGS+=("extraction-qlora=${QLORA_ADAPTER}")
fi

if [ ${#LORA_ARGS[@]} -eq 0 ]; then
  echo "No trained adapters found; serving base model only."
  exec vllm serve "$BASE_MODEL" \
    --dtype float16 \
    --tensor-parallel-size "$TP_SIZE" \
    --max-model-len 2048 \
    --enforce-eager \
    --port "$PORT"
else
  exec vllm serve "$BASE_MODEL" \
    --dtype float16 \
    --tensor-parallel-size "$TP_SIZE" \
    --max-model-len 2048 \
    --enforce-eager \
    --enable-lora \
    --max-lora-rank 16 \
    --lora-modules "${LORA_ARGS[@]}" \
    --port "$PORT"
fi
