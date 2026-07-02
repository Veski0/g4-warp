#!/usr/bin/env python3
"""
Sweep multiple optimization parameters against our champion (n_max=3).
Each test changes ONE thing from the baseline config.
"""
import subprocess, time, requests, json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
LLAMA_SERVER = str(PROJECT_DIR / "llama.cpp" / "build" / "bin" / "llama-server")
MODEL = str(PROJECT_DIR / "models" / "gemma-4-12B-it-qat-UD-Q4_K_XL.gguf")
DRAFT = str(PROJECT_DIR / "models" / "MTP" / "gemma-4-12B-it-Q4_0-MTP.gguf")
PORT = 8096

PROMPTS = {
    "code": "Write a Python function that takes a list of integers and returns the longest increasing subsequence. Include type hints and a docstring.",
    "reasoning": "A farmer has 100 meters of fencing and wants to enclose a rectangular area along a river. What dimensions maximize the enclosed area? Show your work.",
    "narrative": "Write a short story about a lighthouse keeper who discovers a message in a bottle from the future.",
    "factual": "Explain how transformer attention works, including key, query, and value matrices. Be thorough but concise.",
}

# Our champion config as baseline
BASE_CONFIG = {
    "n_max": 3,
    "threads": 16,
    "ctx": 1024,
    "swa_full": False,
    "n_min": 0,
    "ctk": "f16",
    "ctv": "f16",
    "ctkd": "f16",
    "ctvd": "f16",
    "label": "champion(n3)",
}

# Variations to test — each changes ONE thing
VARIATIONS = [
    {**BASE_CONFIG, "n_max": 2, "label": "n_max=2"},
    {**BASE_CONFIG, "n_max": 4, "label": "n_max=4"},
    {**BASE_CONFIG, "threads": 8, "label": "8_threads"},
    {**BASE_CONFIG, "swa_full": True, "label": "swa_full"},
    {**BASE_CONFIG, "ctx": 2048, "label": "ctx=2048"},
    {**BASE_CONFIG, "n_min": 1, "label": "n_min=1"},
    {**BASE_CONFIG, "ctkd": "q4_0", "ctvd": "q4_0", "label": "draft_kv_q4"},
    {**BASE_CONFIG, "ctx": 2048, "ctk": "q8_0", "ctv": "q8_0", "label": "ctx2k+kvq8"},
]

def kill_server():
    subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
    time.sleep(2)

def start_server(config):
    """Start server with given config."""
    cmd = [
        LLAMA_SERVER,
        "-m", MODEL,
        "-md", DRAFT,
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", str(config["n_max"]),
        "--spec-draft-n-min", str(config["n_min"]),
        "-ngl", "99", "-ngld", "4",
        "-fa", "on",
        "-t", str(config["threads"]),
        "-c", str(config["ctx"]),
        "-ctk", config["ctk"], "-ctv", config["ctv"],
        "-ctkd", config["ctkd"], "-ctvd", config["ctvd"],
        "--port", str(PORT),
        "--log-disable",
    ]
    if config.get("swa_full"):
        cmd.append("--swa-full")
    
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    for _ in range(30):
        try:
            r = requests.get(f"http://localhost:{PORT}/health", timeout=2)
            if r.json().get("status") == "ok":
                return proc
        except:
            pass
        time.sleep(1)
    return None

def benchmark():
    """Run benchmark, return dict of results."""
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
        results[label] = round(tps, 1)
    return results

# Main
print("=" * 80)
print("  Parameter Sweep — each row changes ONE thing vs champion (n_max=3)")
print("=" * 80)
print()
print(f"{'Config':<20} {'code':>7} {'reason':>7} {'narrat':>7} {'factual':>7} {'average':>7} {'vs base':>7}")
print("-" * 75)

all_results = {}

for config in VARIATIONS:
    kill_server()
    proc = start_server(config)
    if proc is None:
        print(f"{config['label']:<20}  FAILED TO START")
        continue
    
    results = benchmark()
    all_results[config["label"]] = results
    
    avg = sum(results.values()) / len(results)
    speedup = avg / 34.5
    print(f"{config['label']:<20} {results['code']:>7.1f} {results['reasoning']:>7.1f} "
          f"{results['narrative']:>7.1f} {results['factual']:>7.1f} {avg:>7.1f} {speedup:>6.2f}x")
    
    proc.terminate()
    proc.wait()

kill_server()

# Summary
print()
print("=" * 80)
print("  SUMMARY — ranked by average tok/s")
print("=" * 80)
print()

ranked = sorted(all_results.items(), key=lambda x: sum(x[1].values())/len(x[1]), reverse=True)
for i, (label, results) in enumerate(ranked):
    avg = sum(results.values()) / len(results)
    speedup = avg / 34.5
    marker = " 👑" if i == 0 else ""
    print(f"  {i+1}. {label:<20} {avg:>6.1f} tok/s ({speedup:.2f}x){marker}")

print()
# Best per task
for task in PROMPTS:
    best = max(all_results, key=lambda k: all_results[k][task])
    print(f"  Best {task:<12}: {best:<20} → {all_results[best][task]:.1f} tok/s ({all_results[best][task]/34.5:.2f}x)")

print()
with open(PROJECT_DIR / "results" / "param_sweep.json", "w") as f:
    json.dump(all_results, f, indent=2)
print("  Results saved to results/param_sweep.json")
print("=" * 80)