#!/usr/bin/env python3
"""
Live Telemetry & Benchmark Script for GLM-5.3-Flash + DFlash2
"""
import time
import requests
import json
import sys

def main():
    host = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
    url = f"http://{host}:8000/v1/chat/completions"
    headers = {
        "Authorization": "Bearer local",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "glm-5.3-flash",
        "messages": [
            {"role": "user", "content": "Write an efficient Python implementation of LRU Cache with O(1) operations."}
        ],
        "max_tokens": 150,
        "temperature": 1.0,
        "stream": True
    }

    print(f">>> Connecting to {url}...")
    start_time = time.time()
    ttft = None
    tokens = 0
    first_chunk = ""

    try:
        resp = requests.post(url, headers=headers, json=payload, stream=True, timeout=30)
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
                        tokens += 1
                        if len(first_chunk) < 150:
                            first_chunk += content

        total_time = time.time() - start_time
        decode_time = total_time - (ttft or 0)
        tps = tokens / decode_time if decode_time > 0 else 0

        print(f"Status: {resp.status_code} OK")
        print(f"Time to First Token (TTFT): {ttft:.3f} s ({(ttft*1000):.1f} ms)")
        print(f"Tokens Generated: {tokens}")
        print(f"Decode Throughput: {tps:.2f} tok/s 🚀")
    except Exception as e:
        print(f"Error connecting: {e}")

if __name__ == "__main__":
    main()
