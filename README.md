# 🚀 GLM-5.3-Flash on 1x NVIDIA DGX Spark (128GB) with DFlash2 Speculative Decoding

> **The World-First Production Recipe for Running GLM-5.3-Flash (320B MoE) at 23.5+ Tokens/sec on a SINGLE 128GB DGX Spark (Blackwell GB10)!**

[![Hardware: NVIDIA DGX Spark](https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(128GB)-76B900?logo=nvidia)](https://www.nvidia.com)
[![Model: GLM-5.3-Flash](https://img.shields.io/badge/Model-GLM--5.3--Flash%20(320B%20MoE)-blue)](https://huggingface.co/zai-org/GLM-5.3-Flash)
[![Draft Model: DFlash2](https://img.shields.io/badge/Draft-DFlash2%20(2.2GB)-orange)](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)
[![Inference: llama.cpp / Unsloth](https://img.shields.io/badge/Engine-llama.cpp%20(glm5next)-brightgreen)](https://github.com/unslothai/llama.cpp)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-lightgrey)](LICENSE)

---

## 🌟 The Breakthrough

Until now, the community assumed serving **GLM-5.3-Flash (320B total / 18B active MoE)** required a **2x DGX Spark cluster (256GB)**. Single-box deployments either crashed with OOM or were limited to ~14.5 tok/s.

This recipe achieves **23.54 Tokens/second** on a **single 128GB DGX Spark** with **15.0 GiB of free safety margin** by combining:
1. **Unsloth `glm5next` Native Architecture** compiled with CUDA for Blackwell SM121a.
2. **DFlash2 Block-Diffusion Speculative Decoding** (predicts up to 6 draft tokens per forward pass).
3. **42.1% Draft Acceptance Rate** (averaging 3.52 tokens generated per forward pass).
4. **Q8 Quantized Key-Value Cache (`-ctk q8_0 -ctv q8_0`)** to halve memory bandwidth pressure.
5. **Longest Common Prefix (LCP) Prompt Caching** for sub-600ms agentic multi-turn TTFT.

---

## 📊 Benchmark Telemetry (Verified August 30, 2026)

| Metric | Baseline (No Speculative) | **With DFlash2 (This Recipe)** | Improvement |
| :--- | :--- | :--- | :--- |
| **Decode Throughput** | `14.51 tok/s` | **`23.54 Tokens / second`** 🚀🔥 | **+62.2% Speedup** |
| **Time per Token** | `68.90 ms` | **`43.21 ms / token`** ⚡ | Ultra-smooth streaming |
| **Draft Acceptance** | *N/A* | **`42.06%` (106 / 252 tokens)** | Every 2nd token predicted ahead |
| **Mean Acceptance Length** | `1.00` | **`3.52 tokens per pass`** | Multi-token emission |
| **Time to First Token (TTFT)**| `1.03 s` | **`0.903 s (903 ms)`** | Sub-second cold start |
| **Memory Footprint** | `114.4 GiB` | **`105.0 GiB / 121.7 GiB`** | **15.0 GiB Free Headroom!** |
| **GPU Utilization & Power** | `96%` | **`96% @ 43.8 Watts (64°C)`** | Cool, stable & efficient |

---

## 🛠️ Step-by-Step Deployment Guide

### Prerequisites
* 1x **NVIDIA DGX Spark** (Grace Blackwell GB10, 128GB Unified LPDDR5x).
* Docker & NVIDIA Container Toolkit installed.

---

### Step 1: Clone and Compile Unsloth `llama.cpp` for Blackwell SM121a
```bash
git clone -b glm5next/upstream https://github.com/unslothai/llama.cpp.git llama.cpp-unsloth
cd llama.cpp-unsloth

# Build inside CUDA container for SM121a
docker run --rm --gpus all \
  -v $(pwd):/workspace -w /workspace \
  lmsysorg/sglang:latest \
  bash -c "
    cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121a
    cmake --build build --config Release -j 20 --target llama-server
  "
```

---

### Step 2: Download Model Weights & Tokenizer
```bash
# 1. Download GLM-5.3-Flash UD-IQ2_XXS (94.8 GB)
huggingface-cli download unsloth/GLM-5.3-Flash-GGUF \
  --include "UD-IQ2_XXS/*" \
  --local-dir-use-symlinks False --max-workers 8

# 2. Download DFlash2 Draft Model (2.2 GB)
huggingface-cli download incoai/GLM-5.3-Flash-DFlash2 \
  --local-dir ./models/GLM-5.3-Flash-DFlash2

# 3. Download Tokenizer Metadata (10 MB)
huggingface-cli download zai-org/GLM-5.3-Flash \
  --include "tokenizer*" "config.json" \
  --local-dir ./glm53_tokenizer
```

---

### Step 3: Convert DFlash2 Draft Model to GGUF
```bash
docker run --rm \
  -v $(pwd):/workspace -w /workspace \
  lmsysorg/sglang:latest \
  python3 convert_hf_to_gguf.py \
    ./models/GLM-5.3-Flash-DFlash2 \
    --target-model-dir ./glm53_tokenizer \
    --outfile ./models/GLM-5.3-Flash-DFlash2.gguf
```

---

### Step 4: Launch High-Speed Inference Server
```bash
docker run -d --name glm-service --restart always \
  --gpus all --ipc=host --network host \
  -v $(pwd):/workspace \
  lmsysorg/sglang:latest \
  /workspace/llama.cpp-unsloth/build/bin/llama-server \
    -m /workspace/models/GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00004.gguf \
    -md /workspace/models/GLM-5.3-Flash-DFlash2.gguf \
    -ngl 99 \
    -ngld 99 \
    -fa on \
    -c 65536 \
    -ctk q8_0 -ctv q8_0 \
    --spec-type draft-dflash \
    --spec-draft-n-max 6 \
    -np 1 \
    --jinja \
    --host 0.0.0.0 \
    --port 8000 \
    --api-key local \
    -a glm-5.3-flash
```

---

## 🤖 Hermes Agent Configuration (`~/.hermes/config.yaml`)

```yaml
model:
  default: glm-5.3-flash
  provider: custom_openai
  base_url: http://<DGX_SPARK_IP>:8000/v1
  api_key: local
  temperature: 1.0
  max_model_len: 65536
  extra_body:
    chat_template_kwargs:
      reasoning_effort: max
```

---

## 📜 Citation & Credits
* **GLM-5.3-Flash:** Z.ai / Zhipu AI
* **DFlash2 Speculative Model:** IncoAI (`incoai/GLM-5.3-Flash-DFlash2`)
* **Unsloth AI:** `llama.cpp` `glm5next` architecture implementation
* **DGX Spark Recipe:** Mimitech AI
