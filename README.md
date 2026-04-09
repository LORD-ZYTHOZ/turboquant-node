<div align="center">

# turboquant-node

**TurboQuant (ICLR 2026) for Node.js, Bun, and Apple Silicon MLX**

Rust napi-rs bindings for compressed vector search + MLX KV cache compression for Qwen3.
A real-world case study of integrating TurboQuant into a production multi-agent memory system.

[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-napi--rs-CE422B?style=flat-square&logo=rust)](rust-bindings/)
[![Python](https://img.shields.io/badge/Python-MLX-3776AB?style=flat-square&logo=python)](mlx-kv/)

</div>

---

## What is TurboQuant?

[TurboQuant](https://github.com/RecursiveIntell/turbo-quant) is a vector quantization algorithm from Google Research, published at ICLR 2026. It compresses high-dimensional vectors while preserving the inner products needed for similarity search.

The key property: **you compute similarity directly on compressed codes** — no decompression step.

Pipeline:
```
Input vector (f32[dim])
  → Random orthogonal rotation (QR/Haar)      ← decorrelates dimensions
  → PolarQuant MSE quantization               ← 4–8 bit lossy compression
  → QJL residual sketch (1-bit per projection) ← corrects norm bias
  → TurboCode (radii + angle indices + sign bits)
```

---

## This Repo

Two things:

1. **[`rust-bindings/`](rust-bindings/)** — napi-rs wrapper around the canonical Rust crate.
   Use it from Node.js or Bun to encode embeddings and run compressed similarity search.

2. **[`mlx-kv/`](mlx-kv/)** — Python patches for Qwen3 on Apple Silicon (mlx-lm).
   Asymmetric KV cache compression (K→6bit, V→4bit) that expands effective context
   from ~32k to ~128k tokens on M-series Macs without extra RAM.

And a full **[research writeup](research/FINDINGS.md)** covering what we found across
five repos and two production implementation streams.

---

## Quick Start — Node.js / Bun

### Build the native module

```bash
cd rust-bindings
npm install          # or: bun install
npm run build        # produces turbo-quant-native.darwin-arm64.node (395KB)
```

Requires Rust toolchain: `curl https://sh.rustup.rs | sh`

### Encode embeddings

```typescript
import { NativeQuantizer } from "./rust-bindings/index.js";

// Standard config for 768d embeddings (nomic-embed-text, all-MiniLM, etc.)
// IMPORTANT: seed is baked into stored codes — must match at query time.
const quantizer = new NativeQuantizer(768, 8, 192, 42n);

// Compress an embedding for storage
const embedding = new Float32Array(768); // your 768d float vector
const code: Buffer = quantizer.encode(embedding);
// Store `code` as BYTEA in Postgres

// At search time — no decompression needed
const queryVec = new Float32Array(768); // your query vector
const score: number = quantizer.innerProductEstimate(code, queryVec);
// Higher = more similar
```

### Two-stage search (pre-filter + rerank)

See [`examples/compressed-search.ts`](examples/compressed-search.ts) for the full
two-stage pattern: TurboQuant inner product pre-filter → cosine rerank on full embeddings.

```typescript
import { search } from "./examples/compressed-search.js";

const rows = await db`SELECT id, label, compressed_vector, embedding FROM concepts`;
const results = search(rows, queryEmbedding, { preFilterN: 200, topK: 10 });
```

### Backfill existing embeddings

```bash
THEOREX_PG_HOST=your-pg-host bun examples/backfill.ts
```

See [`examples/backfill.ts`](examples/backfill.ts).

---

## Quick Start — Qwen3 MLX KV Cache

```bash
cd mlx-kv
pip install mlx-lm requests pytest numpy
```

```python
import mlx_lm
from patches.cache_manager import HybridCache
from patches.qwen3_attention import install_caches, patch_qwen3_attention

model, tokenizer = mlx_lm.load("mlx-community/Qwen3-32B-Instruct-4bit")

caches = install_caches(model, window_size=256)
patch_qwen3_attention(model)

response = mlx_lm.generate(model, tokenizer, prompt="...", max_tokens=500)
```

See [`mlx-kv/README.md`](mlx-kv/README.md) for full instructions including needle tests.

---

## Bit Width Guide

| Use case | K bits | V bits | Approx compression | Quality loss |
|----------|--------|--------|--------------------|--------------|
| Max quality | 6 | 4 | ~4x | <0.5% |
| Sweet spot | 4 | 3 | ~6x | ~1.2% |
| Aggressive | 3 | 2 | ~8x | noticeable |

Keys need more bits — they're exponentially more sensitive to quantization error.
Values tolerate more loss because attention score weighting dampens errors.

---

## Key Research Findings

Full writeup: [`research/FINDINGS.md`](research/FINDINGS.md)

**1. QJL must be applied to the RESIDUAL only**
The PyTorch reference implementation broke because it applied QJL to the full vector.
QJL corrects the norm bias left by PolarQuant — applied to the full vector it amplifies variance.

**2. Keys need more bits than values**
`K→6bit, V→4bit` is the correct asymmetric split.
We found a bug in our initial implementation where values were also quantized at 6-bit.

**3. Seed is baked into stored codes**
The random projection matrix is seeded. Any code encoded with `seed=42` must be queried
with a quantizer also created with `seed=42`. Changing the seed invalidates all stored codes.

**4. Kernel fusion matters on Apple Silicon**
Naive sequential ops saturate the memory bus on M-series chips.
The napi-rs Rust path is significantly faster than a pure TypeScript equivalent
because the tight inner loop stays in Rust without crossing the FFI boundary per element.

**5. MLX warmup is mandatory for server use**
MLX uses lazy evaluation. The first inference request after server start produces
garbage output — always send a throwaway warmup prompt before running real tests or benchmarks.

---

## Bugs We Found in Production

Three bugs discovered and fixed during production deployment (see [`mlx-kv/`](mlx-kv/) for full fixes):

| # | Bug | Severity | Where |
|---|-----|----------|-------|
| 1 | Large prefill evicts recent tokens — entire chunk compressed, including most-recent tokens | CRITICAL | `cache_manager.py` |
| 2 | Continuous batching crash — batch dim grows mid-decode, `mx.concatenate` fails | HIGH | `cache_manager.py` + `qwen3_attention.py` |
| 3 | Values quantized at 6-bit instead of 4-bit | MEDIUM | `cache_manager.py` |

---

## Project Structure

```
turboquant-node/
├── README.md                  ← you are here
├── rust-bindings/             ← napi-rs Rust package
│   ├── src/lib.rs             ← NativeQuantizer struct + encode/estimate methods
│   ├── Cargo.toml             ← depends on RecursiveIntell/turbo-quant
│   ├── index.d.ts             ← TypeScript types (auto-generated by napi-rs)
│   └── index.js               ← platform-aware loader
├── examples/
│   ├── compressed-search.ts   ← two-stage pre-filter + rerank pattern
│   └── backfill.ts            ← re-encode existing embeddings
├── mlx-kv/                    ← Python/MLX KV cache compression
│   ├── patches/
│   │   ├── cache_manager.py   ← HybridCache (fp16 window + compressed store)
│   │   ├── qwen3_attention.py ← MonkeyPatch for Qwen3Attention.forward
│   │   └── quantizers.py      ← Lloyd-Max 4-bit and 6-bit codebooks
│   └── tests/
│       ├── conftest.py        ← warmup_server fixture
│       ├── test_cache_manager.py  ← unit tests (all 3 bugs covered)
│       └── test_needle.py     ← needle-in-a-haystack integration tests
└── research/
    └── FINDINGS.md            ← full research writeup
```

---

## Context

This repo was built while integrating TurboQuant into **[Theorex](https://github.com/LORD-ZYTHOZ/Theorex)**,
a persistent multi-agent memory system. Stream 1 replaced Theorex's hand-rolled TypeScript
vector quantizer with the real RecursiveIntell Rust crate. Stream 2 extended Qwen3's
effective context on our local M-series inference setup.

---

<div align="center">

MIT License · Built on [RecursiveIntell/turbo-quant](https://github.com/RecursiveIntell/turbo-quant)

</div>
