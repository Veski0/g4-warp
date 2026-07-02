#!/usr/bin/env python3
"""
g4-warp Phase 1 Benchmark

Compares Gemma 4 12B baseline vs MTP speculative decoding on local hardware.
Uses Ollama's HTTP API for clean, reproducible measurements.

Usage:
    python bench/benchmark.py
"""

import time
import json
import requests
import psutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

OLLAMA_URL = "http://localhost:11434"

# The models we're comparing
MODELS = {
    "baseline": "gemma4:12b",                    # plain Q4, no spec decoding
    "mtp": "pierreprudh/gemma4-12b-mtp",          # Q4 + MTP drafter
}

# Standard test prompts — varied to exercise different generation patterns
PROMPTS = [
    {
        "label": "code",
        "system": "You are a helpful coding assistant.",
        "prompt": "Write a Python function that takes a list of integers and returns the longest increasing subsequence. Include type hints and a docstring.",
        "max_tokens": 512,
    },
    {
        "label": "reasoning",
        "system": "You are a helpful assistant. Think step by step.",
        "prompt": "A farmer has 100 meters of fencing and wants to enclose a rectangular area along a river (no fence needed on the river side). What dimensions maximize the enclosed area? Show your work.",
        "max_tokens": 512,
    },
    {
        "label": "narrative",
        "system": "You are a creative writing assistant.",
        "prompt": "Write a short story (about 300 words) about a lighthouse keeper who discovers a message in a bottle from the future.",
        "max_tokens": 512,
    },
    {
        "label": "factual",
        "system": "You are a helpful assistant.",
        "prompt": "Explain how transformer attention works, including the key, query, and value matrices. Be thorough but concise.",
        "max_tokens": 512,
    },
]

# Warmup prompt (short, just to load model into VRAM)
WARMUP_PROMPT = "What is 2+2? Answer in one word."


@dataclass
class BenchmarkResult:
    model: str
    prompt_label: str
    prompt_text: str
    max_tokens: int
    eval_count: int = 0          # tokens generated
    eval_duration_s: float = 0.0  # generation time in seconds
    load_duration_s: float = 0.0  # model load time
    total_duration_s: float = 0.0
    prompt_eval_count: int = 0    # input tokens
    prompt_eval_duration_s: float = 0.0
    tokens_per_second: float = 0.0
    gpu_mem_used_mb: int = 0
    gpu_mem_total_mb: int = 0
    response_preview: str = ""


def check_ollama():
    """Verify Ollama is running."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
        return True
    except Exception as e:
        print(f"ERROR: Cannot reach Ollama at {OLLAMA_URL}")
        print(f"       {e}")
        print(f"       Is `ollama serve` running?")
        return False


def get_gpu_mem():
    """Get GPU memory usage via nvidia-smi."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            text=True
        ).strip()
        used, total = out.split(", ")
        return int(used), int(total)
    except Exception:
        return 0, 0


def pull_model(model_name):
    """Pull a model if not already available."""
    print(f"  Pulling {model_name}...", end=" ", flush=True)
    try:
        r = requests.post(f"{OLLAMA_URL}/api/pull", json={"name": model_name},
                         stream=True, timeout=300)
        for line in r.iter_lines():
            if line:
                data = json.loads(line)
                if data.get("status") == "success":
                    print("done!")
                    return True
        print("done!")
        return True
    except Exception as e:
        print(f"FAILED: {e}")
        return False


def run_generation(model_name, system, prompt, max_tokens, temperature=1.0, top_p=0.95, top_k=64):
    """Run a single generation and return timing stats."""
    full_prompt = f"{system}\n\n{prompt}" if system else prompt

    payload = {
        "model": model_name,
        "prompt": full_prompt,
        "stream": False,
        "options": {
            "num_predict": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "seed": 42,  # reproducibility
        }
    }

    gpu_before = get_gpu_mem()

    r = requests.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()

    gpu_after = get_gpu_mem()

    result = BenchmarkResult(
        model=model_name,
        prompt_label="",  # filled by caller
        prompt_text=prompt,
        max_tokens=max_tokens,
        eval_count=data.get("eval_count", 0),
        eval_duration_s=data.get("eval_duration", 0) / 1e9,  # ns -> s
        load_duration_s=data.get("load_duration", 0) / 1e9,
        total_duration_s=data.get("total_duration", 0) / 1e9,
        prompt_eval_count=data.get("prompt_eval_count", 0),
        prompt_eval_duration_s=data.get("prompt_eval_duration", 0) / 1e9,
        gpu_mem_used_mb=gpu_after[0],
        gpu_mem_total_mb=gpu_after[1],
        response_preview=data.get("response", "")[:200],
    )

    if result.eval_duration_s > 0:
        result.tokens_per_second = result.eval_count / result.eval_duration_s

    return result


def warmup(model_name):
    """Run a short generation to load the model into VRAM."""
    print(f"  Warming up {model_name}...", end=" ", flush=True)
    try:
        run_generation(model_name, "", WARMUP_PROMPT, 10)
        print("done!")
        return True
    except Exception as e:
        print(f"FAILED: {e}")
        return False


def main():
    print("=" * 70)
    print("  g4-warp Phase 1: Gemma 4 12B Baseline vs MTP Speculative Decoding")
    print("=" * 70)
    print()

    if not check_ollama():
        sys.exit(1)

    # Show system info
    print("System:")
    g = get_gpu_mem()
    print(f"  GPU VRAM: {g[0]}MB / {g[1]}MB used")
    print(f"  RAM: {psutil.virtual_memory().total / (1024**3):.0f}GB "
          f"({psutil.virtual_memory().available / (1024**3):.0f}GB available)")
    print()

    # Pull models if needed
    print("Ensuring models are available:")
    for label, model in MODELS.items():
        pull_model(model)
    print()

    # Run benchmarks
    all_results = []

    for model_label, model_name in MODELS.items():
        print(f"\n{'─' * 70}")
        print(f"  Model: {model_name} ({model_label})")
        print(f"{'─' * 70}")

        # Warmup
        warmup(model_name)
        gpu_after_warmup = get_gpu_mem()
        print(f"  VRAM after warmup: {gpu_after_warmup[0]}MB / {gpu_after_warmup[1]}MB")

        # Run each prompt
        for prompt in PROMPTS:
            print(f"\n  [{prompt['label']}] Generating up to {prompt['max_tokens']} tokens...")

            result = run_generation(
                model_name,
                prompt["system"],
                prompt["prompt"],
                prompt["max_tokens"],
            )
            result.prompt_label = prompt["label"]

            print(f"    Tokens:     {result.eval_count}")
            print(f"    Time:       {result.eval_duration_s:.2f}s")
            print(f"    Speed:      {result.tokens_per_second:.1f} tok/s")
            print(f"    VRAM:       {result.gpu_mem_used_mb}MB / {result.gpu_mem_total_mb}MB")
            print(f"    Preview:    {result.response_preview[:120]}...")

            all_results.append(result)

        # Unload model to free VRAM before next model
        try:
            requests.post(f"{OLLAMA_URL}/api/generate",
                         json={"model": model_name, "keep_alive": 0}, timeout=10)
        except:
            pass
        time.sleep(2)  # let VRAM settle

    # Summary
    print(f"\n{'=' * 70}")
    print("  SUMMARY")
    print(f"{'=' * 70}")
    print(f"\n{'Model':<35} {'Prompt':<12} {'Tokens':>7} {'Time':>8} {'tok/s':>8}")
    print("─" * 70)

    for r in all_results:
        model_short = r.model.split("/")[-1] if "/" in r.model else r.model
        print(f"{model_short:<35} {r.prompt_label:<12} {r.eval_count:>7} "
              f"{r.eval_duration_s:>7.2f}s {r.tokens_per_second:>7.1f}")

    # Speedup comparison
    print(f"\n{'─' * 70}")
    print("  Speedup (MTP vs baseline):")
    for prompt in PROMPTS:
        base = next((r for r in all_results if r.model == MODELS["baseline"]
                     and r.prompt_label == prompt["label"]), None)
        mtp = next((r for r in all_results if r.model == MODELS["mtp"]
                    and r.prompt_label == prompt["label"]), None)
        if base and mtp and base.tokens_per_second > 0:
            speedup = mtp.tokens_per_second / base.tokens_per_second
            print(f"    {prompt['label']:<12}: {base.tokens_per_second:.1f} → "
                  f"{mtp.tokens_per_second:.1f} tok/s  ({speedup:.2f}x)")

    # Save results
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    results_file = results_dir / f"bench_{timestamp}.json"

    results_data = []
    for r in all_results:
        results_data.append({
            "model": r.model,
            "prompt_label": r.prompt_label,
            "eval_count": r.eval_count,
            "eval_duration_s": r.eval_duration_s,
            "tokens_per_second": r.tokens_per_second,
            "gpu_mem_used_mb": r.gpu_mem_used_mb,
            "gpu_mem_total_mb": r.gpu_mem_total_mb,
            "prompt_eval_count": r.prompt_eval_count,
            "prompt_eval_duration_s": r.prompt_eval_duration_s,
        })

    with open(results_file, "w") as f:
        json.dump(results_data, f, indent=2)

    print(f"\n  Results saved to: {results_file}")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()