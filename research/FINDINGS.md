# TurboQuant — Full Research Findings

> A production case study: integrating TurboQuant (ICLR 2026) into a multi-agent
> memory system (Theorex) and expanding Qwen3's KV cache on Apple Silicon.

---

## Background

We needed two things:

1. **Faster embedding search** in Theorex — 4320+ concept embeddings searched at every agent query.
   The existing hand-rolled TypeScript quantizer was a simplified Johnson-Lindenstrauss approximation,
   not the real algorithm.

2. **Longer context for Qwen3 32B** on an M-series Mac — KV cache RAM was the bottleneck.
   At fp16, a 32k context fills ~8GB of memory. Compressing to 3–3.5 bits targets ~128k effective context.

---

## Repos Evaluated

| Repo | What it is | Verdict |
|------|-----------|---------|
| `LORD-ZYTHOZ/turboquant` | vLLM + Triton kernels, ICLR 2026 reference | GPU-only, CUDA kernels, not portable |
| `LORD-ZYTHOZ/turboquant-pytorch` | HuggingFace DynamicCache hook, pure PyTorch | Good reference; QJL misapplied (see Finding 1) |
| `LORD-ZYTHOZ/turboquant-model` | Post-training weight quantization | Different problem — not KV cache or embeddings |
| `antgroup/cakekv` | KV cache **eviction** (drop tokens) | Complementary system, not compression |
| `RecursiveIntell/turbo-quant` | Rust crate, canonical PolarQuant+QJL | **Used for Stream 1** |

---

## Key Findings

### Finding 1: QJL must be applied to the RESIDUAL only

The `turboquant-pytorch` repo failed tests with QJL enabled. Investigation revealed it was
applying QJL to the full input vector. The paper's authors clarified in a Medium post:

> QJL is a 1-bit residual correction on the error left after PolarQuant.
> Applied to the full vector, softmax amplifies variance and produces garbage.
> Applied to the residual, it corrects the norm bias that PolarQuant introduces.

The `RecursiveIntell/turbo-quant` Rust crate implements this correctly — QJL on the residual.
The pytorch repo's fix was to disable QJL entirely, which "reintroduces destructive norm bias"
according to the paper authors — correct for inner product approximation requires QJL on the residual.

**Lesson:** If you implement TurboQuant yourself and QJL breaks your tests, check WHERE you're
applying it. Residual only.

---

### Finding 2: Keys need significantly more bits than values

K-cache is "exponentially more sensitive" to quantization error than V-cache.
The correct asymmetric allocation:

| Cache | Bits | Reason |
|-------|------|--------|
| Keys  | 6    | Inner product of queries with keys determines what to attend to — errors here corrupt attention |
| Values | 4   | Errors in values are dampened by the attention score weighting |

We found a bug in our initial implementation where values were quantized at 6-bit (the same as keys)
because a copy-paste error used the 6-bit Lloyd-Max codebook in both paths.
Fixed to: `KEY_BITS=6, VALUE_BITS=4`.

---

### Finding 3: Seed is part of the contract

The TurboQuantizer creates a deterministic random projection matrix seeded with an integer.
This matrix is what makes `innerProductEstimate` meaningful — query and stored code must
use the same projections.

**Critical:** If you change the seed, all previously stored codes become meaningless.
You must re-encode everything with the new seed.

In our Postgres schema we store codes as plain `BYTEA` (no length constraint).
The seed is embedded in the quantizer configuration, not the codes themselves.
Document your seed and never change it without a full backfill.

---

### Finding 4: napi6 required for BigInt in napi-rs

When building the Rust napi-rs wrapper, the default `napi4` feature doesn't support BigInt.
The TurboQuantizer seed is a `u64`, which maps to JavaScript's `bigint`.

```toml
# Wrong (default)
napi = { version = "2", features = ["napi4"] }

# Correct
napi = { version = "2", features = ["napi6"] }
```

---

### Finding 5: MLX lazy evaluation — warmup is mandatory

MLX (Apple's ML framework) uses lazy evaluation. The first inference call after server
start triggers compilation of the compute graph. Without a warmup request, the first
real inference produces garbage output.

In tests: always send a throwaway warmup prompt before testing model output quality.
In production servers: send one warmup request in the startup sequence before accepting
real traffic.

---

### Finding 6: Kernel fusion is essential on Apple Silicon

Naive sequential ops (rotate → quantize → sketch as separate passes) saturate the
memory bus on M-series chips. Each pass reads and writes the full activation array.
The Rust crate does this as a single fused pass over the data — this is why using
the Rust crate via napi-rs is significantly faster than a pure TypeScript equivalent.

---

### Finding 7: Large prefill bug in hybrid caches (CRITICAL)

When implementing a hybrid fp16/compressed cache, a non-obvious bug: if the prefill
prompt is longer than your fp16 window size, naive eviction compresses the entire
prefill chunk — including the most recent tokens that should remain in fp16.

```python
# Wrong: compresses entire chunk including recent tokens
evict_all(chunk)

# Correct: only evict the oldest tokens, keep newest `window_size` in fp16
excess = len(window) - window_size
evict_oldest(excess)
keep_in_window(newest_window_size)
```

This caused the 2K needle test to fail — the needle was within the window distance
from the end of the prefill, but was being compressed because the full prefill
exceeded window size.

---

## Bit Width Reference

| Use case | K bits | V bits | Total | Compression | Degradation |
|----------|--------|--------|-------|-------------|-------------|
| Max quality | 6 | 4 | ~3.5 | 4x | <0.5% |
| Sweet spot | 4 | 3 | ~3.0 | 6x | ~1.2% |
| Aggressive | 3 | 2 | ~2.5 | 8x | noticeable |
| Our config (embed search) | 8 | — | 8 | 1.2x | <0.1% (recall@10 mode) |

For **embedding search** (Stream 1), we used 8-bit with 192 projections — prioritising recall
over compression. For a 768d vector this gives ~2545 bytes vs 3072 bytes fp32 (~1.2x compression).
The real gain is search speed: inner product estimation runs on compressed codes directly,
without loading the full fp32 vectors.

---

## CakeKV — Complementary System

[antgroup/cakekv](https://github.com/antgroup/cakekv) solves a different but related problem:
KV cache **eviction** (which tokens to drop entirely) vs TurboQuant's **compression** (how
to shrink remaining tokens).

They stack: evict less important tokens with CakeKV, compress the survivors with TurboQuant.
CakeKV's layer-adaptive approach (different layers get different token budgets based on attention
entropy) is particularly interesting. It includes `qwen2_attn_forward_cake` — a useful reference
for hooking into Qwen attention layers.

Note: CakeKV currently requires FlashAttention2 (GPU only). A native MLX port would make it
usable on Apple Silicon.

---

## Stream 1 Results (Theorex Embedding Search)

- Replaced hand-rolled 32-byte JL/1-bit TypeScript quantizer
- 4320 concepts re-backfilled with real TurboCode (2545 bytes each, ~80x larger — stores actual PolarQuant+QJL)
- 1260 tests pass, first run, no debugging round needed
- Config: `NativeQuantizer(768, 8, 192, 42n)`

## Stream 2 Results (Qwen3 MLX KV Cache)

- Hybrid cache: 256-token fp16 window + compressed long-term store
- 3 production bugs found and fixed
- 27 unit tests passing in ~1s
- 3 needle tests (2K, 4K, baseline) passing on warm server
- Batch-size fallback handles mlx-lm continuous batching correctly

---

*Built 2026-03-31 → 2026-04-03*
*Part of the [Theorex](https://github.com/LORD-ZYTHOZ/Theorex) multi-agent memory system.*
