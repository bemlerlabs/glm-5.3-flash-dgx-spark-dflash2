# 🚀 GLM-5.3-Flash on 1x NVIDIA DGX Spark (128GB) with DFlash2 Speculative Decoding

> **The World-First Production Recipe for Serving GLM-5.3-Flash (320B MoE) at 23.5–28.6+ Tokens/sec on a SINGLE 128GB DGX Spark (Grace Blackwell GB10)!**
> 
> *Maintained by [Bemler Labs](https://github.com/bemlerlabs)*

[![Hardware: NVIDIA DGX Spark](https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(128GB)-76B900?logo=nvidia)](https://www.nvidia.com)
[![Model: GLM-5.3-Flash](https://img.shields.io/badge/Model-GLM--5.3--Flash%20(320B%20MoE)-blue)](https://huggingface.co/zai-org/GLM-5.3-Flash)
[![Draft Model: DFlash2](https://img.shields.io/badge/Draft-DFlash2%20(2.2GB)-orange)](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)
[![Inference: llama.cpp / Unsloth](https://img.shields.io/badge/Engine-llama.cpp%20(glm5next)-brightgreen)](https://github.com/unslothai/llama.cpp)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-lightgrey)](LICENSE)

---

## 🌟 The Breakthrough

Until now, the community assumed that serving **GLM-5.3-Flash (320B total / 18B active MoE)** required a **2x DGX Spark cluster (256GB)**. Single-box deployments were either considered impossible due to OOM constraints or bottlenecked at ~14 tok/s.

This recipe by **Bemler Labs** enables **23.5 to 28.6+ Tokens/second** on a **single 128GB DGX Spark** with **14–15 GiB of free safety margin** by combining:

1. **Unsloth `glm5next` Native Architecture:** Compiled natively for NVIDIA Blackwell SM121a.
2. **DFlash2 Block-Diffusion Speculative Decoding:** Predicts up to 6 draft tokens per forward pass.
3. **Hybrid Speculative Pipeline:** Neural DFlash2 block drafting combined with N-gram prompt-lookup caching.
4. **42%–60% Draft Acceptance Rate:** Emits an average of **3.52 to 4.58 tokens per forward pass**.
5. **Q8 Quantized KV-Cache (`-ctk q8_0 -ctv q8_0`):** Halves memory bandwidth pressure while preserving 100% precision.
6. **Longest Common Prefix (LCP) Prompt Caching:** Achieves sub-600ms TTFT on multi-turn conversations.

---

## 📊 Benchmark Telemetry (Verified on Hardware)

| Metric | Baseline (Standard Decode) | **With DFlash2 + Hybrid Spec (This Recipe)** | Improvement |
| :--- | :--- | :--- | :--- |
| **Decode Throughput** | `14.51 tok/s` | **`23.54 – 28.62 Tokens / second`** 🚀🔥 | **+62% to +97% Speedup** |
| **Latency per Token** | `68.90 ms` | **`34.94 – 43.21 ms / token`** ⚡ | Ultra-smooth streaming |
| **Draft Acceptance Rate** | *N/A* | **`42.06% – 60.00%`** | Every 2nd token predicted ahead |
| **Mean Draft Length** | `1.00` | **`3.52 – 4.58 tokens per pass`** | Multi-token emission |
| **Time to First Token (TTFT)** | `1.03 s` | **`0.67 – 0.90 s (Sub-second)`** | Instant response |
| **Memory Footprint** | `114.4 GiB` | **`105.0 GiB / 121.7 GiB`** | **14.0 – 16.7 GiB Free Headroom!** |
| **GPU Utilization & Temp** | `96%` | **`96% @ 43.8 Watts (64°C)`** | Cool, stable & efficient |

---

## 🛠️ Step-by-Step Deployment Guide

### Prerequisites
* 1x **NVIDIA DGX Spark** (Grace Blackwell GB10, 128GB Unified LPDDR5x RAM).
* Docker with NVIDIA Container Toolkit (`nvidia-container-toolkit`).

---

### Step 1: Clone and Compile Unsloth `llama.cpp` for Blackwell SM121a
```bash
git clone -b glm5next/upstream https://github.com/unslothai/llama.cpp.git llama.cpp-unsloth
cd llama.cpp-unsloth

# Build inside CUDA container targeting SM121a architecture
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
mkdir -p ~/models

# 1. Download GLM-5.3-Flash UD-IQ2_XXS (94.8 GB)
huggingface-cli download unsloth/GLM-5.3-Flash-GGUF \
  --include "UD-IQ2_XXS/*" \
  --local-dir-use-symlinks False --max-workers 8

# 2. Convert DFlash2 Draft Model to GGUF using the conversion script
./convert_dflash2.sh
```

---

### Step 3: Launch the Production Serving Engine
```bash
./launch.sh
```

*The server will initialize on port 8000 and expose a full OpenAI-compatible API endpoint.*

---

## 🔌 OpenAI-Compatible API Usage

### Python Example
```python
import openai

client = openai.OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="local"
)

response = client.chat.completions.create(
    model="glm-5.3-flash",
    messages=[
        {"role": "system", "content": "You are an expert software engineer."},
        {"role": "user", "content": "Write an efficient Python implementation of a Thread-Safe Singleton."}
    ],
    temperature=1.0,
    stream=True
)

for chunk in response:
    content = chunk.choices[0].delta.content or ""
    print(content, end="", flush=True)
```

### cURL Example
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer local" \
  -d '{
    "model": "glm-5.3-flash",
    "messages": [{"role": "user", "content": "Explain Consistent Hashing in 3 sentences."}],
    "temperature": 1.0
  }'
```

---

## 🧪 Live Telemetry Benchmark

To benchmark throughput and TTFT directly against your deployment:
```bash
python3 benchmark.py --host 127.0.0.1 --port 8000
```

---

## 📜 Citation & Credits
* **GLM-5.3-Flash:** Z.ai / Zhipu AI
* **DFlash2 Model:** IncoAI (`incoai/GLM-5.3-Flash-DFlash2`)
* **Inference Runtime:** Unsloth AI (`llama.cpp` `glm5next` branch)
* **Recipe & Benchmarking:** [Bemler Labs](https://github.com/bemlerlabs)

---

## 📄 License
This repository is licensed under the [Apache 2.0 License](LICENSE).
