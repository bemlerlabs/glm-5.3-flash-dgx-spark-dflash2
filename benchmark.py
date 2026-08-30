#!/usr/bin/env python3
"""
Live Telemetry & Throughput Benchmark Script
GLM-5.3-Flash + DFlash2 Speculative Decoding on DGX Spark
Maintained by: Bemler Labs (https://github.com/bemlerlabs)
"""

import time
import requests
import json
import sys
import argparse

def run_benchmark(host: str, port: int, api_key: str, max_tokens: int, prompt: str):
    url = f"http://{host}:{port}/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "glm-5.3-flash",
        "messages": [
            {"role": "system", "content": "You are an expert software engineer."},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "stream": True
    }

    print("====================================================================")
    print(f"🚀 Running Benchmark against {url}")
    print(f"Prompt: {prompt[:70]}...")
    print("====================================================================")

    start_time = time.time()
    ttft = None
    tokens_received = 0
    first_chunk = ""

    try:
        resp = requests.post(url, headers=headers, json=payload, stream=True, timeout=60)
        resp.raise_for_status()

        for line in resp.iter_lines():
            if line:
                decoded = line.decode("utf-8")
                if decoded.startswith("data: ") and decoded != "data: [DONE]":
                    if ttft is None:
                        ttft = time.time() - start_time
                    data = json.loads(decoded[6:])
                    delta = data["choices"][0]["delta"]
                    content = delta.get("content") or delta.get("reasoning_content") or ""
                    if content:
                        tokens_received += 1
                        if len(first_chunk) < 160:
                            first_chunk += content

        total_time = time.time() - start_time
        decode_time = total_time - (ttft or 0)
        tps = tokens_received / decode_time if decode_time > 0 else 0

        print(f"Status:                      200 OK ✅")
        print(f"Time to First Token (TTFT):  {ttft:.3f} s ({(ttft*1000):.1f} ms) ⚡")
        print(f"Tokens Generated:            {tokens_received}")
        print(f"Decode Throughput:           {tps:.2f} tok/s 🚀🔥")
        print(f"Total Request Duration:      {total_time:.2f} s")
        print("--------------------------------------------------------------------")
        print(f"Output Excerpt: {first_chunk.strip()}...")
        print("====================================================================")

    except Exception as e:
        print(f"❌ Error running benchmark: {e}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Benchmark GLM-5.3-Flash + DFlash2 Serving Engine")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Server host IP / domain")
    parser.add_argument("--port", type=int, default=8000, help="Server port (default: 8000)")
    parser.add_argument("--api-key", type=str, default="local", help="API Key")
    parser.add_argument("--max-tokens", type=int, default=150, help="Max tokens to generate")
    parser.add_argument("--prompt", type=str, default="Write an efficient Python implementation of LRU Cache with O(1) operations.", help="Test prompt")
    args = parser.parse_args()

    run_benchmark(args.host, args.port, args.api_key, args.max_tokens, args.prompt)

if __name__ == "__main__":
    main()
