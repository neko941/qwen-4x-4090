#!/usr/bin/env bash
set -euo pipefail
: "${LLAMA_SERVER_BIN:?Set path to the Qwen4-capable llama-server binary}"
: "${QWEN_MODEL:?Set path to Qwen4 Q4_K_M shard 1}"
: "${QWEN_API_KEY_FILE:?Set path to the API-key file}"
test -x "$LLAMA_SERVER_BIN"
test -s "$QWEN_MODEL"
test -s "$QWEN_API_KEY_FILE"

ctx_size="${QWEN_CTX_SIZE:-65536}"
parallel="${QWEN_PARALLEL:-1}"
batch_size="${QWEN_BATCH_SIZE:-4096}"
ubatch_size="${QWEN_UBATCH_SIZE:-1024}"
cache_k="${QWEN_CACHE_TYPE_K:-q8_0}"
cache_v="${QWEN_CACHE_TYPE_V:-q8_0}"
export CUDA_VISIBLE_DEVICES="${QWEN_CUDA_DEVICES:-0,1,2,3}"
tensor_split="${QWEN_TENSOR_SPLIT:-1,1,1,1}"
split_mode="${QWEN_SPLIT_MODE:-layer}"
spec_args=()
if [[ "${QWEN_MTP:-1}" == 1 ]]; then
  : "${QWEN_MTP_MODEL:?Set path to the Qwen4 Q4_0 MTP GGUF}"
  test -s "$QWEN_MTP_MODEL"
  spec_args=(--spec-type draft-mtp --spec-draft-model "$QWEN_MTP_MODEL"
    --spec-draft-n-max "${QWEN_MTP_N_MAX:-2}" --spec-draft-type-k q8_0 --spec-draft-type-v q8_0)
fi

exec "$LLAMA_SERVER_BIN" \
  --model "$QWEN_MODEL" --alias qwen4-35b-a3b \
  --host 127.0.0.1 --port 11329 --api-key-file "$QWEN_API_KEY_FILE" \
  --no-webui --slots --jinja --ctx-size "$ctx_size" --parallel "$parallel" \
  --batch-size "$batch_size" --ubatch-size "$ubatch_size" \
  --flash-attn on --cache-type-k "$cache_k" --cache-type-v "$cache_v" \
  --gpu-layers 999 --split-mode "$split_mode" --tensor-split "$tensor_split" --fit off \
  --load-mode none --lazy-mode auto \
  "${spec_args[@]}"
