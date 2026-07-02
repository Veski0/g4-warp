#!/usr/bin/env python3
"""
Sweep --spec-draft-n-max to find the optimal draft token count.
Tests n_max = 1, 3, 5, 8, 10, 15 across all 4 prompt types.
"""
import subprocess, time, requests, json, sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
LLAMA_SERVER = str(PROJECT_DIR / "llama.cpp" / "build" / "bin" / "llama-server")
MODEL = str(PROJECT_DIR / "models" / "gemma-4-12B-it-qat-UD-Q4_K_XL.gguf")
DRAFT = str(PROJECT_DIR / "models" / "MTP" / "gemma-4-12B-it-Q4_0-MTP.gguf")
PORT = 8095

N_MAX_VALUES = [1, 3, 5, 8, 10, 15]

PROMPTS = {
    "code": "Write a Python function that takes a list of integers and returns the longest increasing subsequence. Include type hints and a docstring.",
    "reasoning": "A farmer has 100 meters of fencing and wants to enclose a rectangular area along a river. What dimensions maximize the enclosed area? Show your work.",
    "narrative": "Write a short story about a lighthouse keeper who discovers a message in a bottle from the future.",
    "factual": "Explain how transformer attention works, including key, query, and value matrices. Be thorough but concise.",
}

def kill_server():
    subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
    time.sleep(2)

def start_server(n_max):
    """Start llama-server with given n_max, return process."""
    proc = subprocess.Popen(
        [LLAMA_SERVER,
         "-m", MODEL,
         "-md", DRAFT,
         "--spec-type", "draft-mtp",
         "--spec-draft-n-max", str(n_max),
         "-ngl", "99", "-ngld", "4",
         "-fa", "on",
         "-t", "16",
         "-c", "1024",
         "--port", str(PORT),
         "--log-disable"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    # Wait for server to be ready
    for _ in range(30):
        try:
            r = requests.get(f"http://localhost:{PORT}/health", timeout=2)
            if r.json().get("status") == "ok":
                return proc
        except:
            pass
        time.sleep(1)
    print(f"  ERROR: Server didn't start for n_max={n_max}")
    return None

def benchmark(n_max):
    """Run benchmark for a given n_max value."""
    url = f"http://localhost:{PORT}/v1/chat/completions"
    
    # Warmup
    try:
        requests.post(url, json={
            "model": "g", "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": 20, "temperature": 1.0, "top_p": 0.95, "seed": 42
        }, timeout=60)
    except:
        pass
    
    results = {}
    for label, prompt in PROMPTS.items():
        start = time.time()
        r = requests.post(url, json={
            "model": "g",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 256, "temperature": 1.0, "top_p": 0.95, "seed": 42
        }, timeout=120)
        elapsed = time.time() - start
        tokens = r.json().get("usage", {}).get("completion_tokens", 0)
        tps = tokens / elapsed if elapsed > 0 else 0
        results[label] = {"tokens": tokens, "elapsed": elapsed, "tps": tps}
    
    return results

# Main sweep
all_results = {}

print("=" * 75)
print("  n_max Sweep — Q4_0 draft on GPU, F16 KV cache, ctx=1024")
print("=" * 75)
print()
print(f"{'n_max':>5}  {'code':>7} {'reason':>7} {'narrat':>7} {'factual':>7} {'average':>7}")
print("-" * 50)

for n_max in N_MAX_VALUES:
    kill_server()
    proc = start_server(n_max)
    if proc is None:
        continue
    
    results = benchmark(n_max)
    all_results[n_max] = results
    
    avg = sum(r["tps"] for r in results.values()) / len(results)
    print(f"{n_max:>5}  {results['code']['tps']:>7.1f} {results['reasoning']['tps']:>7.1f} "
          f"{results['narrative']['tps']:>7.1f} {results['factual']['tps']:>7.1f} {avg:>7.1f}")
    
    proc.terminate()
    proc.wait()

kill_server()

# Find optimal n_max per prompt type
print()
print("=" * 75)
print("  Best n_max per prompt type:")
print("=" * 75)
for label in PROMPTS:
    best_n = max(all_results, key=lambda n: all_results[n][label]["tps"])
    best_tps = all_results[best_n][label]["tps"]
    print(f"  {label:<12}: n_max={best_n:>2}  →  {best_tps:.1f} tok/s  ({best_tps/34.5:.2f}x)")

# Overall best
best_overall = max(all_results, key=lambda n: sum(r["tps"] for r in all_results[n].values()))
best_avg = sum(r["tps"] for r in all_results[best_overall].values()) / len(PROMPTS)
print(f"\n  Best overall: n_max={best_overall}  →  {best_avg:.1f} tok/s avg  ({best_avg/34.5:.2f}x)")
print("=" * 75)

# Save results
import json
with open(PROJECT_DIR / "results" / "nmax_sweep.json", "w") as f:
    json.dump(all_results, f, indent=2)
print(f"\n  Results saved to results/nmax_sweep.json")