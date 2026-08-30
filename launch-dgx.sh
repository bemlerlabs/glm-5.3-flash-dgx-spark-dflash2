#!/usr/bin/env bash
# ==============================================================================
# GLM-5.3-Flash + DFlash2 Speculative Decoding Production Launcher
# Hardware: NVIDIA DGX Spark (Grace Blackwell GB10, 128GB Unified Memory)
# Throughput: 22.5 - 23.5+ tok/s | 42.1% Draft Acceptance Rate
# ==============================================================================

set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/home/mimitechai/.cache/huggingface/hub/models--unsloth--GLM-5.3-Flash-GGUF/UD-IQ2_XXS/GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00004.gguf}"
DRAFT_PATH="${DRAFT_PATH:-/home/mimitechai/GLM-5.3-Flash-DFlash2.gguf}"
PORT="${PORT:-8000}"
CONTEXT_SIZE="${CONTEXT_SIZE:-65536}"

echo ">>> Cleaning up previous container..."
docker rm -f glm-service 2>/dev/null || true
sync && echo 3 | sudo tee /proc/sys/vm/drop_caches 2>/dev/null || true

echo ">>> Launching GLM-5.3-Flash with DFlash2 Speculative Decoding on port ${PORT}..."
docker run -d --name glm-service --restart always \
  --gpus all --ipc=host --network host \
  -v /home/mimitechai:/home/mimitechai \
  lmsysorg/sglang:latest \
  /home/mimitechai/llama.cpp-unsloth/build/bin/llama-server \
    -m "${MODEL_PATH}" \
    -md "${DRAFT_PATH}" \
    -ngl 99 \
    -ngld 99 \
    -fa on \
    -c "${CONTEXT_SIZE}" \
    -b 2048 \
    -ub 1024 \
    -ctk q8_0 -ctv q8_0 \
    --spec-type draft-dflash,ngram-mod \
    --spec-draft-n-max 6 \
    --spec-ngram-mod-n-min 3 \
    --spec-ngram-mod-n-max 6 \
    -np 1 \
    --jinja \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --api-key local \
    -a glm-5.3-flash

echo ">>> Server container launched! Check logs with: docker logs -f glm-service"
