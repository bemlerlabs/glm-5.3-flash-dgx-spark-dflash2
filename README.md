# GLM-5.3-Flash on 1x NVIDIA DGX Spark (128GB) with DFlash2 Speculative Decoding

A straightforward recipe for serving **GLM-5.3-Flash (320B MoE)** on a **single 128GB NVIDIA DGX Spark (Grace Blackwell GB10)** using GGUF quantization, Q8 KV-cache, and DFlash2 speculative decoding.

[![Hardware: NVIDIA DGX Spark](https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(128GB)-76B900?logo=nvidia)](https://www.nvidia.com)
[![Model: GLM-5.3-Flash](https://img.shields.io/badge/Model-GLM--5.3--Flash%20(320B%20MoE)-blue)](https://huggingface.co/zai-org/GLM-5.3-Flash)
[![Draft Model: DFlash2](https://img.shields.io/badge/Draft-DFlash2%20(2.2GB)-orange)](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2)
[![Inference: llama.cpp](https://img.shields.io/badge/Engine-llama.cpp%20(glm5next)-brightgreen)](https://github.com/unslothai/llama.cpp)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-lightgrey)](LICENSE)

---

## Overview

This repository provides a tested configuration to run GLM-5.3-Flash on a single 128GB DGX Spark. By pairing the base quantized weights with the DFlash2 draft model and an 8-bit KV-cache, inference throughput sits between **23.5 and 35 tok/s** while maintaining **~14GB of free RAM margin**.

### Key Components
* **Base Model:** GLM-5.3-Flash (UD-IQ2_XXS, ~94.8GB).
* **Draft Model:** IncoAI DFlash2 (2.2GB GGUF).
* **Inference Runtime:** `llama.cpp` (`glm5next` branch) compiled for Blackwell SM121a.
* **Context & Cache:** 64k context length (`-c 65536`) with 8-bit quantized KV-cache (`-ctk q8_0 -ctv q8_0`).
* **Speculative Method:** DFlash block-diffusion (`--spec-type draft-dflash,ngram-mod`) with up to 6 draft tokens.

---

## Benchmark Telemetry

Observed performance metrics on a single 128GB DGX Spark:

| Metric | Standard Decoding | With DFlash2 Speculative Decoding |
| :--- | :--- | :--- |
| **Decode Throughput** | `~14.5 tok/s` | **`23.5 – 34.9 tok/s`** |
| **Latency per Token** | `~68.9 ms` | **`28.6 – 43.2 ms`** |
| **Draft Acceptance Rate** | — | **`42% – 66%`** (~3.5 to 5.0 tokens / pass) |
| **Time to First Token (TTFT)** | `~1.0 s` | **`< 1.0 s`** (cached turns: sub-second) |
| **Memory Footprint** | `~114 GiB` | **`~105 GiB / 121.7 GiB`** (~14–16 GiB headroom) |
| **Operating Temperature** | `~64°C` | **`~68–70°C @ 37–44W`** |

---

## Setup & Deployment

### Prerequisites
* 1x **NVIDIA DGX Spark** (Grace Blackwell GB10, 128GB Unified Memory).
* Docker & NVIDIA Container Toolkit installed.

---

### 1. Compile `llama.cpp` for Blackwell SM121a
```bash
git clone -b glm5next/upstream https://github.com/unslothai/llama.cpp.git llama.cpp-unsloth
cd llama.cpp-unsloth

docker run --rm --gpus all \
  -v $(pwd):/workspace -w /workspace \
  lmsysorg/sglang:latest \
  bash -c "
    cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121a
    cmake --build build --config Release -j 20 --target llama-server
  "
```

---

### 2. Download Weights & Convert DFlash2
```bash
mkdir -p ~/models

# Download base model weights (UD-IQ2_XXS)
huggingface-cli download unsloth/GLM-5.3-Flash-GGUF \
  --include "UD-IQ2_XXS/*" \
  --local-dir-use-symlinks False --max-workers 8

# Convert DFlash2 draft model to GGUF
./convert_dflash2.sh
```

---

### 3. Start the Server
```bash
./launch.sh
```

By default, the server listens on `http://0.0.0.0:8000` with an OpenAI-compatible API.

---

## API Usage

### Python (`openai` library)
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="local"
)

response = client.chat.completions.create(
    model="glm-5.3-flash",
    messages=[
        {"role": "user", "content": "Explain consistent hashing with a brief Python example."}
    ],
    temperature=1.0,
    stream=True
)

for chunk in response:
    content = chunk.choices[0].delta.content or ""
    print(content, end="", flush=True)
```

### cURL
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer local" \
  -d '{
    "model": "glm-5.3-flash",
    "messages": [{"role": "user", "content": "Hello!"}],
    "temperature": 1.0
  }'
```

---

## Benchmarking

A simple benchmark script is included to test TTFT and generation throughput:
```bash
python3 benchmark.py --host 127.0.0.1 --port 8000
```

---

## Credits & References
* [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) by Zhipu AI / Z.ai
* [DFlash2 Draft Model](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2) by IncoAI
* [llama.cpp](https://github.com/unslothai/llama.cpp) Unsloth `glm5next` architecture implementation

---

## License
[Apache 2.0](LICENSE)
