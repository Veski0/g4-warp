# g4-warp

> **34.5 → 72.7 tok/s on an RTX 3060 12GB — zero custom kernel code.**

Gemma 4 12B ships with a Multi-Token Prediction (MTP) drafter that enables
speculative decoding with shared KV cache. By combining a hardware-targeted
llama.cpp build with tuned MTP parameters, we achieve **2.11× average
speedup** over the stock Ollama baseline — and profiling confirms the result
is at **96% of theoretical efficiency**.

---

## Quick Start

### 1. Clone & build llama.cpp

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_COMPRESSION_MODE=speed \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF

cmake --build build --config Release -j
```

> **`CMAKE_CUDA_ARCHITECTURES` is the single most important flag.** Set it to
> your GPU's compute capability (e.g. `86` for Ampere RTX 30-series, `89` for
> Ada RTX 40-series, `75` for Turing RTX 20-series). Ollama ships a generic
> build — targeting your specific architecture alone gave us **+23%**.

### 2. Download the models

```bash
mkdir -p models/MTP

# Main model — QAT Q4_K_XL (6.3 GB)
# From: https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF
huggingface-cli download unsloth/gemma-4-12B-it-qat-GGUF \
  gemma-4-12B-it-qat-UD-Q4_K_XL.gguf \
  --local-dir models

# MTP drafter — Q4_0 (253 MB)
huggingface-cli download unsloth/gemma-4-12B-it-qat-GGUF \
  gemma-4-12B-it-Q4_0-MTP.gguf \
  --local-dir models/MTP
```

### 3. Launch the optimized server

```bash
llama.cpp/build/bin/llama-server \
  -m models/gemma-4-12B-it-qat-UD-Q4_K_XL.gguf \
  -md models/MTP/gemma-4-12B-it-Q4_0-MTP.gguf \
  --spec-type draft-mtp \
  --spec-draft-n-max 3 \
  -ngl 99 -ngld 4 \
  -fa on \
  -t 8 \
  -c 2048 \
  --swa-full
```

Then connect any OpenAI-compatible client to `http://localhost:8080`.

---

## What Each Flag Does

| Flag | Value | Why |
|---|---|---|
| `-m` | main model (Q4_K_XL, 6.3 GB) | Quantized main model on GPU |
| `-md` | MTP drafter (Q4_0, 253 MB) | Lightweight draft model — Q4_0 is 3.25× faster than BF16 while maintaining good acceptance |
| `--spec-type draft-mtp` | MTP speculative decoding | Uses Gemma 4's built-in MTP architecture with shared KV cache |
| `--spec-draft-n-max 3` | 3 draft tokens per step | Sweet spot — too few wastes the verify pass, too many wastes compute on rejections |
| `-ngl 99` | all 48 layers on GPU | Full offload of main model |
| `-ngld 4` | all 4 draft layers on GPU | Draft model on CPU is a disaster (12–21 tok/s) |
| `-fa on` | flash attention | Reduces attention memory and enables batched verification with zero overhead |
| `-t 8` | 8 CPU threads | Matches physical core count; SMT threads cause memory bandwidth contention |
| `-c 2048` | 2048 context window | Keeps KV cache small; full-size SWA cache reduces attention overhead |
| `--swa-full` | full sliding window attention | Gemma 4 uses interleaved SWA — this enables the full-size window efficiently |

---

## Results

### Final Benchmark (256 tokens, 4 prompt types)

| Prompt type | Ollama baseline | Champion config | Speedup |
|---|---|---|---|
| code | 34.5 tok/s | 79.2 tok/s | 2.31× |
| reasoning | 34.6 tok/s | 76.4 tok/s | 2.23× |
| narrative | 34.5 tok/s | 61.2 tok/s | 1.78× |
| factual | 34.5 tok/s | 73.9 tok/s | 2.14× |
| **average** | **34.5 tok/s** | **72.7 tok/s** | **2.11×** |

**VRAM usage:** 7.7 GB / 12 GB (comfortable headroom)

### Optimization Journey

| Step | Change | tok/s | vs original | How |
|---|---|---|---|---|
| 0 | Ollama `gemma4:12b` (Q4_K_M, generic build) | 34.5 | 1.00× | Baseline |
| 1 | Custom llama.cpp build (SM 8.6, CUDA graphs, FA all quants) | 42.4 | 1.23× | Architecture-targeted compilation beats generic builds |
| 2 | Q4_0 MTP drafter on GPU (spec decoding, n_max=5) | 55.5 | 1.61× | MTP architecture enables spec decoding with shared KV |
| 3 | n_max=3 (was 5) | 66.6 | 1.93× | Fewer draft tokens = less wasted verification on rejections |
| 4 | 8 threads (was 16) | 70.3 | 2.04× | Eliminates SMT contention on memory-bound workload |
| 5 | `--swa-full` + ctx=2048 | 72.7 | 2.11× | Full-size SWA cache reduces attention overhead |

---

## Key Findings

### 1. Architecture-targeted compilation matters (+23%)

Ollama ships a generic llama.cpp build. Compiling with
`CMAKE_CUDA_ARCHITECTURES=86` plus CUDA graphs and flash-attention for all
quant types gave an immediate 23% boost on the base model alone.

### 2. Q4_0 draft beats BF16 draft on memory-bound GPUs

| Draft model | Size | tok/s avg | Why |
|---|---|---|---|
| Q4_0 | 253 MB | 66.6 | Fast execution, good-enough acceptance rate |
| BF16 | 822 MB | 42.3 | Better acceptance but 3.25× slower per forward pass |

On a 300 GB/s bandwidth GPU, draft execution speed matters more than draft
precision. The BF16 version's higher acceptance rate was completely offset by
its slower inference.

### 3. n_max=3 is the sweet spot

Too few draft tokens (n_max=2 → 1.29×) wastes the verification pass. Too many
(n_max=8 → 1.53×) wastes compute on rejected tokens. n_max=3 balances draft
cost against acceptance rate.

### 4. Match thread count to physical cores

The Ryzen 1700x has 8 physical cores / 16 SMT threads. Using 16 threads caused
memory bandwidth contention on this memory-bound workload. Dropping to 8 threads
(one per physical core) added +6%.

### 5. The draft model MUST be on GPU

Running the draft model on CPU made speculative decoding *slower* than no
speculative decoding at all (12–21 tok/s vs 42.4 tok/s).

### 6. The implementation is at 96% of theoretical efficiency

Detailed profiling of the per-step time budget:

```
Per-step breakdown (spec decoding, n_max=3):
  Weight read (6.3 GB @ 300 GB/s):  21.5 ms  (71%)
  Attention (48 layers, batch=4):    5.05 ms  (17%)
  Draft model (3 fwd passes):         2.40 ms   (8%)
  CPU overhead (sync, memcpy):        1.30 ms   (4%)
  ──────────────────────────────────────────────
  Theoretical:                       29.0 ms
  Actual:                            30.3 ms
  Efficiency:                         96%
```

Flash attention shares K/V across query positions, so batched verification
(batch=4) has **zero attention overhead** versus single-token decoding. The
original hypothesis that "batched attention costs 4× more" was incorrect.

The base model alone runs at 90% of memory bandwidth limit (42.4 vs 46.5 tok/s
theoretical). Custom Q4 GEMM kernels would provide minimal improvement.

---

## Gemma 4 12B Architecture

| Property | Value |
|---|---|
| Parameters | 11.95B (dense) |
| Layers | 48 |
| Vocabulary | 262K |
| Context window | 256K |
| License | Apache 2.0 |

### Attention (interleaved pattern)

```
[L, L, L, L, L, G] × 8 = 48 layers

40 Local layers (SWA):
  Sliding window 1024, GQA (8 KV heads, 2:1), dim 256, RoPE freq_base 10,000

8 Global layers (full attention):
  Full context, MQA (1 KV head for 16 query heads!), dim 512, RoPE freq_base 1,000,000
```

### MTP Drafter (gemma4-assistant)

| Property | Value |
|---|---|
| Parameters | 423M |
| Layers | 4 |
| Formats | BF16 (822 MB) or Q4_0 (253 MB) |
| KV cache | Shared with main model (`is_mem_shared = true`) |
| Generation | Autoregressive (sequential, not parallel MTP) |
| Max prediction | 4 tokens (`nextn_predict_layers: 4`) |

---

## Repository Structure

```
g4-warp/
├── README.md                 # this file
├── .gitignore
├── bench/                    # benchmark & sweep scripts
│   ├── run_champion.sh       # one-command champion server launch
│   ├── benchmark.py          # Ollama API comparison (baseline vs MTP)
│   ├── sweep_nmax.py          # n_max parameter sweep
│   ├── sweep_params.py        # single-parameter sweep (threads, ctx, KV quant, etc.)
│   └── sweep_combos.py        # combination sweep (stacking the winners)
├── results/                  # saved benchmark data
│   ├── bench_20260702_121157.json
│   ├── nmax_sweep.json
│   ├── param_sweep.json
│   └── combo_sweep.json
├── notes/
│   └── profiling.md          # detailed profiling analysis
└── kernels/                  # (empty — custom kernels proved unnecessary)
```

> **Models and the llama.cpp build are not committed** — see Quick Start for
> download and build instructions.

---

## Adapting to Other Hardware

This project was tuned for an RTX 3060 12GB, but the approach generalises:

1. **Set `CMAKE_CUDA_ARCHITECTURES` to your GPU's compute capability.** This is
   the highest-impact single change.
2. **Set `-t` to your physical core count** (not SMT thread count).
3. **Ensure the draft model fits comfortably in VRAM alongside the main model.**
   If VRAM is tight, Q4_0 is the right draft quantization.
4. **Sweep `--spec-draft-n-max`** — the optimal value depends on your GPU's
   compute-to-bandwidth ratio. Start at 3 and sweep 1–8.
5. **Use `--swa-full`** if your context window is small enough that the full SWA
   cache fits in VRAM.

### Hardware used in this project

| Component | Spec |
|---|---|
| GPU | RTX 3060 12GB (Ampere, SM 8.6, 28 SMs, 360 GB/s theoretical) |
| CPU | Ryzen 1700x (8 physical cores / 16 SMT threads) |
| RAM | 96 GB DDR4 |
| CUDA | 12.9 |
| llama.cpp | commit `4fc4ec5` (tag `b9859`) |

---

## Reproducing the Benchmarks

```bash
# Phase 1: baseline comparison (requires Ollama with gemma4:12b)
python bench/benchmark.py

# Phase 2: n_max sweep (requires built llama-server + models)
python bench/sweep_nmax.py

# Phase 3: single-parameter sweep
python bench/sweep_params.py

# Phase 4: combination sweep
python bench/sweep_combos.py

# Or just launch the champion config:
./bench/run_champion.sh
```

All results are saved to `results/` as JSON.

---

## Future Work

Since profiling showed 96% efficiency, custom kernels are not the path forward.
Remaining opportunities:

1. **Acceptance rate improvement** — combine MTP with n-gram drafting
   (`--spec-type draft-mtp,ngram-simple`) for higher acceptance on repetitive content
2. **Q8_0 draft model** — between Q4_0 (fast, lower acceptance) and BF16 (slow,
   higher acceptance) — may be the Goldilocks point
3. **Draft sampling tuning** — the draft model uses top_k=10; tuning this could
   shift the acceptance/draft-time tradeoff
4. **Longer context optimization** — at 2048 context, KV cache is small. At 32K+
   context, KV cache quantization and tiered caching (VRAM + DDR4) would matter

---

## Credits

- **Models**: [unsloth/gemma-4-12B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF)
- **Inference engine**: [llama.cpp](https://github.com/ggml-org/llama.cpp)
- **Model**: Gemma 4 12B Unified (Apache 2.0)

## License

Benchmark scripts and documentation in this repository are released under the
MIT License. The models and llama.cpp have their own respective licenses.
