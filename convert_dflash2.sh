#!/usr/bin/env bash
# ==============================================================================
# DFlash2 to GGUF Conversion Script
# Maintained by: Bemler Labs (https://github.com/bemlerlabs)
# ==============================================================================

set -euo pipefail

MODEL_DIR="${MODEL_DIR:-$HOME/models}"
mkdir -p "${MODEL_DIR}"

echo ">>> 1. Downloading DFlash2 Safetensors weights..."
huggingface-cli download incoai/GLM-5.3-Flash-DFlash2 \
  --local-dir "${MODEL_DIR}/GLM-5.3-Flash-DFlash2"

echo ">>> 2. Downloading GLM-5.3-Flash Tokenizer metadata..."
huggingface-cli download zai-org/GLM-5.3-Flash \
  --include "tokenizer*" "config.json" \
  --local-dir "${MODEL_DIR}/glm53_tokenizer"

echo ">>> 3. Converting DFlash2 model to GGUF format..."
docker run --rm \
  -v "${HOME}":"${HOME}" \
  -w "${HOME}/llama.cpp-unsloth" \
  lmsysorg/sglang:latest \
  python3 convert_hf_to_gguf.py \
    "${MODEL_DIR}/GLM-5.3-Flash-DFlash2" \
    --target-model-dir "${MODEL_DIR}/glm53_tokenizer" \
    --outfile "${MODEL_DIR}/GLM-5.3-Flash-DFlash2.gguf"

echo "✅ Conversion complete! Output file: ${MODEL_DIR}/GLM-5.3-Flash-DFlash2.gguf"
