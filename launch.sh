#!/usr/bin/env bash
# ==============================================================================
# GLM-5.3-Flash + DFlash2 Speculative Decoding Production Launcher
# Hardware: 1x NVIDIA DGX Spark (Grace Blackwell GB10, 128GB Unified Memory)
# Maintained by: Bemler Labs (https://github.com/bemlerlabs)
# Throughput: 23.5 - 28.6 tok/s | 42 - 60% Draft Acceptance Rate
# ==============================================================================

set -euo pipefail

# Configuration defaults (override via environment variables)
MODEL_DIR="${MODEL_DIR:-$HOME/models}"
MODEL_PATH="${MODEL_PATH:-$MODEL_DIR/GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00004.gguf}"
DRAFT_PATH="${DRAFT_PATH:-$MODEL_DIR/GLM-5.3-Flash-DFlash2.gguf}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"
API_KEY="${API_KEY:-local}"
CONTEXT_SIZE="${CONTEXT_SIZE:-65536}"
BATCH_SIZE="${BATCH_SIZE:-2048}"
UBATCH_SIZE="${UBATCH_SIZE:-1024}"
DRAFT_N_MAX="${DRAFT_N_MAX:-6}"

echo "===================================================================="
echo "🚀 Bemler Labs: GLM-5.3-Flash + DFlash2 DGX Spark Serving Engine"
echo "===================================================================="
echo "Model Path:     ${MODEL_PATH}"
echo "Draft Path:     ${DRAFT_PATH}"
echo "Context Size:   ${CONTEXT_SIZE}"
echo "Batch / uBatch: ${BATCH_SIZE} / ${UBATCH_SIZE}"
echo "Port:           ${PORT}"
echo "===================================================================="

# Check if model files exist
if [ ! -f "${MODEL_PATH}" ]; then
  echo "❌ Error: Target model file not found at: ${MODEL_PATH}"
  echo "Please check your MODEL_DIR path or download the model weights first."
  exit 1
fi

if [ ! -f "${DRAFT_PATH}" ]; then
  echo "❌ Error: DFlash2 draft model file not found at: ${DRAFT_PATH}"
  echo "Please convert the DFlash2 safetensors to GGUF using convert_dflash2.sh"
  exit 1
fi

echo ">>> Cleaning up previous container..."
docker rm -f glm-service 2>/dev/null || true
sync && echo 3 | sudo tee /proc/sys/vm/drop_caches 2>/dev/null || true

echo ">>> Launching GLM-5.3-Flash with DFlash2 Speculative Decoding..."
docker run -d --name glm-service --restart always \
  --gpus all --ipc=host --network host \
  -v "${HOME}":"${HOME}" \
  lmsysorg/sglang:latest \
  "${HOME}/llama.cpp-unsloth/build/bin/llama-server" \
    -m "${MODEL_PATH}" \
    -md "${DRAFT_PATH}" \
    -ngl 99 \
    -ngld 99 \
    -fa on \
    -c "${CONTEXT_SIZE}" \
    -b "${BATCH_SIZE}" \
    -ub "${UBATCH_SIZE}" \
    -ctk q8_0 -ctv q8_0 \
    --spec-type draft-dflash,ngram-mod \
    --spec-draft-n-max "${DRAFT_N_MAX}" \
    --spec-ngram-mod-n-min 3 \
    --spec-ngram-mod-n-max 6 \
    -np 1 \
    --jinja \
    --host "${HOST}" \
    --port "${PORT}" \
    --api-key "${API_KEY}" \
    -a glm-5.3-flash

echo ">>> Container started successfully!"
echo ">>> View logs in real-time with: docker logs -f glm-service"
echo ">>> Health check: curl http://localhost:${PORT}/health"
