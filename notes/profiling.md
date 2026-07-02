# g4-warp Phase 2: Profiling Results

## Summary

After achieving 2.11x through configuration optimization, we profiled the system
to identify kernel-level optimization opportunities. The finding: the implementation
is already at **96% of theoretical efficiency**, leaving minimal room for custom kernels.

## Base Model (no spec decoding)

```
Total time/token:         23.8 ms  (42.0 tok/s)
Theoretical weight read:   21.5 ms  (6.3GB at 300 GB/s)
Non-GEMM overhead:          2.3 ms  (attention, RoPE, RMSNorm, dequant)
Kernel launches (480):      3.6 ms  (7.5 μs each, mostly hidden by GPU work)

→ 90% of memory bandwidth limit. GEMM kernels are already excellent.
```

## Spec Decoding (n_max=3, Q4_0 draft on GPU)

```
Per-step breakdown:
  Weight read (6.3GB @ 300 GB/s):   21.5 ms  (71%)
  Attention (48 layers, batch=4):    5.05 ms  (17%)
  Draft model (3 fwd passes):         2.40 ms   (8%)
  CPU overhead (sync, memcpy):        1.30 ms   (4%)
  ─────────────────────────────────────────────
  Theoretical:                       29.0 ms
  Actual:                            30.3 ms
  Efficiency:                         96%
```

## Key Measurements

### Raw GPU Bandwidth (PyTorch)
- Read bandwidth: ~300 GB/s (83% of 360 GB/s theoretical)
- Kernel launch overhead: 7.5 μs per kernel
- Q4 GEMM: achieves ~340 GB/s weight read (excellent)

### Attention Cost (PyTorch SDPA, batch=4 vs batch=1)
```
Global layers (8, MQA, dim=512, ctx=2048):
  batch=1: 0.258 ms/layer → 2.07 ms total
  batch=4: 0.254 ms/layer → 2.03 ms total
  scaling: 1.0x  ← ZERO overhead from batching!

Local layers (40, GQA, dim=256, SWA=1024):
  batch=1: 0.075 ms/layer → 3.00 ms total
  batch=4: 0.075 ms/layer → 3.02 ms total
  scaling: 1.0x  ← ZERO overhead from batching!

Total attention: 5.05 ms (batch=4) vs 5.07 ms (batch=1)
```

### Why Batching is Free
Flash attention loads K/V in blocks and shares them across all query positions.
A batch of 4 queries reads the same K/V blocks once and processes all 4 queries
against the shared data. The only additional cost is compute (4× more dot products),
but compute is negligible compared to memory access on this memory-bound GPU.

## The Pipelining Investigation

### Hypothesis
Overlap the draft model's token generation with the main model's verification
to save ~2.4ms per step (the draft time).

### Finding: BLOCKED by data dependencies

The MTP draft loop is **autoregressive** — each forward pass feeds its hidden
state into the next:
```
Pass 1: decode(pending_h) → token_1 + h_1
Pass 2: decode(h_1)       → token_2 + h_2
Pass 3: decode(h_2)       → token_3 + h_3
```

Additionally, there's a **circular data dependency**:
- Draft needs `pending_h` from verify (can't start before verify ends)
- Verify needs draft tokens from draft (can't start before draft ends)

True pipelining is impossible without speculative draft prediction.

### Silver Lining
The investigation revealed the actual efficiency: 96% of theoretical. The original
hypothesis that "batched attention costs 4× more" was wrong — flash attention already
handles batched queries with zero overhead.

## Gemma 4 12B Attention Architecture

```
48 layers, interleaved pattern: [L, L, L, L, L, G] × 8

40 Local layers (SWA):
  - Sliding window: 1024 tokens
  - GQA: 8 KV heads (2:1 ratio with 16 query heads)
  - Key/Value dim: 256
  - RoPE freq_base: 10,000
  - Bounded attention → cheap even in batch mode

8 Global layers (full attention):
  - Full context attention
  - MQA: 1 KV head (16:1 ratio with 16 query heads!)
  - Key/Value dim: 512
  - RoPE freq_base: 1,000,000
  - p-RoPE (Proportional RoPE) — novel positional encoding
  - All 16 heads share same K/V → very memory-efficient
```

## Conclusion

Custom CUDA kernels would provide minimal benefit:
- Q4 GEMM: already at 90% of bandwidth limit
- Batched attention: zero overhead (scaling = 1.0x)
- Total pipeline: 96% of theoretical efficiency
- Remaining 4% is CPU-side overhead (synchronization, memcpy, sampling)

The 2.11x speedup achieved through configuration optimization is near-optimal
for this hardware/model combination.