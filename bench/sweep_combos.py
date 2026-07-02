#!/usr/bin/env python3
"""
Combine the top performers: 8_threads + swa_full + ctx=2048
"""
import subprocess, time, requests, json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
LLAMA_SERVER = str(PROJECT_DIR / "llama.cpp" / "build" / "bin" / "llama-server")
MODEL = str(PROJECT_DIR / "models" / "gemma-4-12B-it-qat-UD-Q4_K_XL.gguf")
DRAFT = str(PROJECT_DIR / "models" / "MTP" / "gemma-4-12B-it-Q4_0-MTP.gguf")
PORT = 8097

PROMPTS = {
    "code": "Write a Python function that takes a list of integers and returns the longest increasing subsequence. Include type hints and a docstring.",
    "reasoning": "A farmer has 100 meters of fencing and wants to enclose a rectangular area along a river. What dimensions maximize the enclosed area? Show your work.",
    "narrative": "Write a short story about a lighthouse keeper who discovers a message in a bottle from the future.",
    "factual": "Explain how transformer attention works, including key, query, and value matrices. Be thorough but concise.",
}

COMBOS = [
    {"label": "8t", "n_max": 3, "threads": 8, "ctx": 1024, "swa": False},
    {"label": "8t+swa", "n_max": 3, "threads": 8, "ctx": 1024, "swa": True},
    {"label": "8t+ctx2k", "n_max": 3, "threads": 8, "ctx": 2048, "swa": False},
    {"label": "8t+swa+ctx2k", "n_max": 3, "threads": 8, "ctx": 2048, "swa": True},
    {"label": "8t+swa+ctx4k", "n_max": 3, "threads": 8, "ctx": 4096, "swa": True},
]

def kill_server():
    subprocess.run(["pkill", "-x", "llama-server"], capture_output=True)
    time.sleep(2)

def start_server(cfg):
    cmd = [
        LLAMA_SERVER,
        "-m", MODEL,
        "-md", DRAFT,
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", str(cfg["n_max"]),
        "-ngl", "99", "-ngld", "4",
        "-fa", "on",
        "-t", str(cfg["threads"]),
        "-c", str(cfg["ctx"]),
        "--port", str(PORT),
        "--log-disable",
    ]
    if cfg["swa"]:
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
    url = f"http://localhost:{PORT}/v1/chat/completions"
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

print("=" * 80)
print("  Combination Sweep — stacking the winners")
print("=" * 80)
print()
print(f"{'Config':<20} {'code':>7} {'reason':>7} {'narrat':>7} {'factual':>7} {'average':>7} {'vs base':>7}")
print("-" * 75)

all_results = {}
for cfg in COMBOS:
    kill_server()
    proc = start_server(cfg)
    if proc is None:
        print(f"{cfg['label']:<20}  FAILED")
        continue
    
    results = benchmark()
    all_results[cfg["label"]] = results
    avg = sum(results.values()) / len(results)
    speedup = avg / 34.5
    print(f"{cfg['label']:<20} {results['code']:>7.1f} {results['reasoning']:>7.1f} "
          f"{results['narrative']:>7.1f} {results['factual']:>7.1f} {avg:>7.1f} {speedup:>6.2f}x")
    
    proc.terminate()
    proc.wait()

kill_server()

print()
print("=" * 80)
best = max(all_results, key=lambda k: sum(all_results[k].values())/len(PROMPTS))
best_avg = sum(all_results[best].values()) / len(PROMPTS)
print(f"  CHAMPION: {best} → {best_avg:.1f} tok/s ({best_avg/34.5:.2f}x)")
print()
print("  Per-task best:")
for task in PROMPTS:
    b = max(all_results, key=lambda k: all_results[k][task])
    print(f"    {task:<12}: {b:<20} {all_results[b][task]:.1f} tok/s ({all_results[b][task]/34.5:.2f}x)")
print("=" * 80)

with open(PROJECT_DIR / "results" / "combo_sweep.json", "w") as f:
    json.dump(all_results, f, indent=2)
print(f"\n  Saved to results/combo_sweep.json")