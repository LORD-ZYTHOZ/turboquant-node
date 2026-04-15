<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0a0a0a,50:1a0d00,100:2a1400&height=200&section=header&text=TURBOQUANT-NODE&fontSize=42&fontColor=ff8800&animation=fadeIn&fontAlignY=38&desc=ICLR%202026%20Vector%20Quantization%20%E2%80%94%20Node.js%20%2F%20Bun%20%2F%20Apple%20Silicon&descAlignY=58&descColor=ffaa44" width="100%"/>

<br/>

[![Typing SVG](https://readme-typing-svg.demolab.com?font=JetBrains+Mono&size=15&duration=2600&pause=700&color=FF8800&center=true&vCenter=true&multiline=true&repeat=true&width=800&height=80&lines=%24+bun+run+build+%23+napi-rs+%E2%86%92+turbo-quant-native.darwin-arm64.node;%E2%96%88+ENCODE+768d+%E2%86%92+2545B+TurboCode+%7C+PolarQuant%2BQJL+%E2%96%88;%E2%96%88+SEARCH+4320+concepts+%7C+no+decompression+%7C+faster+%E2%96%88)](https://git.io/typing-svg)

<br/>

![Rust](https://img.shields.io/badge/Rust-napi--rs-black?style=for-the-badge&logo=rust&logoColor=ff8800&labelColor=000000&color=1a0d00)
![Node](https://img.shields.io/badge/Node.js%20%2F%20Bun-Runtime-black?style=for-the-badge&logo=bun&logoColor=ff8800&labelColor=000000&color=1a0d00)
![Python](https://img.shields.io/badge/Python-MLX-black?style=for-the-badge&logo=python&logoColor=ff8800&labelColor=000000&color=1a0d00)
![ICLR](https://img.shields.io/badge/ICLR-2026-black?style=for-the-badge&logoColor=ffaa44&labelColor=000000&color=2a1400)
![Apple](https://img.shields.io/badge/Apple%20Silicon-M--series-black?style=for-the-badge&logo=apple&logoColor=ff8800&labelColor=000000&color=1a0d00)

</div>

---

```
╔══════════════════════════════════════════════════════════════════════════════╗
║  🔬  TURBOQUANT (ICLR 2026) — NODE.JS + BUN + APPLE SILICON MLX  🔬        ║
║                                                                              ║
║  Rust napi-rs bindings for compressed vector search.                        ║
║  MLX KV cache compression for Qwen3 — 32k → 128k context on M-series.      ║
║  Production case study. 7 research findings. 3 bugs found and fixed.        ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

<br/>

## > WHAT_IS_TURBOQUANT.exe

[TurboQuant](https://github.com/RecursiveIntell/turbo-quant) is a vector quantization algorithm from Google Research, published at ICLR 2026. It compresses high-dimensional vectors while preserving the inner products needed for similarity search.

The key property: **similarity is computed directly on compressed codes — no decompression step.**

```
Input vector  (f32[768])
  → Random orthogonal rotation     ← QR/Haar — decorrelates dimensions
  → PolarQuant MSE quantization    ← 4–8 bit lossy compression
  → QJL residual sketch            ← 1-bit per projection, corrects norm bias
  → TurboCode (radii + angles + sign bits)
```

---

## > THIS_REPO.exe

Two production streams — one research writeup:

```
Stream 1  →  rust-bindings/    napi-rs wrapper for Node.js / Bun
             Compressed embedding search. No decompression at query time.

Stream 2  →  mlx-kv/           Python patches for Qwen3 on Apple Silicon
             Asymmetric KV cache (K→6bit, V→4bit). 32k → 128k effective context.

Research  →  research/FINDINGS.md   7 findings from 5 repos, 2 implementation streams
```

Built while integrating TurboQuant into **[Theorex](https://github.com/LORD-ZYTHOZ/Theorex)** — a persistent multi-agent memory system running 4320+ concept embeddings at query time.

---

## > ARCHITECTURE.exe

```mermaid
graph LR
    subgraph JS["⚡ NODE.JS / BUN"]
        NQ["NativeQuantizer\n(768, 8, 192, 42n)"]
        ENC["encode(f32[768])\n→ Buffer 2545B"]
        EST["innerProductEstimate()\n→ similarity score"]
    end

    subgraph RUST["🦀 RUST (napi-rs)"]
        ROT["Orthogonal Rotation\nQR / Haar matrix"]
        PQ["PolarQuant\nLloyd-Max codebook"]
        QJL["QJL Residual Sketch\n1-bit projections"]
        TC["TurboCode\nradii + angles + signs"]
    end

    subgraph MLX["🍎 APPLE SILICON MLX"]
        HC["HybridCache\n256-token fp16 window"]
        CS["Compressed Store\nK→6bit · V→4bit"]
        QA["Qwen3Attention\nMonkeyPatch forward()"]
    end

    NQ --> ROT
    ROT --> PQ
    PQ --> QJL
    QJL --> TC
    TC --> ENC
    ENC --> EST

    QA --> HC
    HC --> CS

    style JS fill:#1a0d00,stroke:#ff8800,color:#ff8800
    style RUST fill:#0d0800,stroke:#ffaa44,color:#ffaa44
    style MLX fill:#0a0a0a,stroke:#ff6600,color:#ff6600
```

---

## > QUICKSTART_NODE.exe

```bash
cd rust-bindings
npm install          # or: bun install
npm run build        # → turbo-quant-native.darwin-arm64.node (395KB)
# Requires: curl https://sh.rustup.rs | sh
```

```typescript
import { NativeQuantizer } from "./rust-bindings/index.js";

// 768d embeddings — nomic-embed-text, all-MiniLM, etc.
// seed is baked into stored codes — must match at query time
const quantizer = new NativeQuantizer(768, 8, 192, 42n);

// Compress for storage (Postgres BYTEA, Redis, etc.)
const embedding = new Float32Array(768);
const code: Buffer = quantizer.encode(embedding);

// Search — no decompression needed
const queryVec = new Float32Array(768);
const score: number = quantizer.innerProductEstimate(code, queryVec);
```

### Two-stage search pattern

```typescript
import { search } from "./examples/compressed-search.js";

// Pre-filter 200 candidates on compressed codes → rerank top 10 on full embeddings
const rows = await db`SELECT id, label, compressed_vector, embedding FROM concepts`;
const results = search(rows, queryEmbedding, { preFilterN: 200, topK: 10 });
```

---

## > QUICKSTART_MLX.exe

```bash
cd mlx-kv
pip install mlx-lm requests pytest numpy
```

```python
import mlx_lm
from patches.cache_manager import HybridCache
from patches.qwen3_attention import install_caches, patch_qwen3_attention

model, tokenizer = mlx_lm.load("mlx-community/Qwen3-32B-Instruct-4bit")

# 256-token fp16 window + compressed long-term store
caches = install_caches(model, window_size=256)
patch_qwen3_attention(model)

# MLX is lazy — ALWAYS warmup before real inference
_ = mlx_lm.generate(model, tokenizer, prompt="warmup", max_tokens=1)

response = mlx_lm.generate(model, tokenizer, prompt="...", max_tokens=500)
```

---

## > BIT_WIDTH_GUIDE.exe

```
┌─────────────────┬────────┬────────┬─────────────┬──────────────┐
│  Use Case       │ K bits │ V bits │ Compression │ Quality Loss │
├─────────────────┼────────┼────────┼─────────────┼──────────────┤
│  Max quality    │   6    │   4    │     ~4x     │   < 0.5%     │
│  Sweet spot     │   4    │   3    │     ~6x     │   ~ 1.2%     │
│  Aggressive     │   3    │   2    │     ~8x     │  noticeable  │
│  Embed search   │   8    │   —    │     ~1.2x   │   < 0.1%     │
└─────────────────┴────────┴────────┴─────────────┴──────────────┘

Keys need more bits — exponentially more sensitive to quantization error.
Values tolerate more loss — attention score weighting dampens errors.
```

---

## > RESEARCH_FINDINGS.exe

<details>
<summary><strong>▶ 7 findings from 5 repos and 2 production streams</strong></summary>

**Finding 1 — QJL must target the residual only**
The PyTorch reference broke because it applied QJL to the full input vector. QJL corrects the norm bias left by PolarQuant — on the full vector it amplifies variance. The RecursiveIntell Rust crate applies it correctly. If your QJL tests fail, check where it's being applied.

**Finding 2 — Asymmetric bit allocation is not optional**
`K→6bit, V→4bit` is the correct split. We found a copy-paste bug where values were quantized at 6-bit. Fixed.

**Finding 3 — Seed is baked into stored codes**
The random projection matrix is seeded. Changing the seed invalidates all stored codes. Document it. Never change it without a full backfill.

**Finding 4 — napi6 required for BigInt**
Default `napi4` doesn't support BigInt. The seed is a `u64` → JS `bigint`. Use `features = ["napi6"]` in `Cargo.toml`.

**Finding 5 — MLX warmup is mandatory**
MLX uses lazy evaluation. First inference after server start produces garbage. Always send a throwaway prompt before running real tests or accepting traffic.

**Finding 6 — Kernel fusion matters on Apple Silicon**
Naive sequential ops saturate the memory bus on M-series. The Rust crate fuses rotate → quantize → sketch into one pass. Significantly faster than equivalent TypeScript.

**Finding 7 — Large prefill evicts recent tokens (CRITICAL)**
If prefill > window size, naive eviction compresses the full chunk including most-recent tokens. Only evict the oldest `excess` tokens; keep newest `window_size` in fp16. This caused 2K needle test failures.

Full writeup: [`research/FINDINGS.md`](research/FINDINGS.md)

</details>

---

## > BUGS_FIXED.exe

```
┌───┬──────────────────────────────────────────────────────────────┬──────────┐
│ # │ Bug                                                          │ Severity │
├───┼──────────────────────────────────────────────────────────────┼──────────┤
│ 1 │ Large prefill evicts recent tokens — compresses too eagerly  │ CRITICAL │
│ 2 │ Continuous batching crash — batch dim grows mid-decode       │ HIGH     │
│ 3 │ V-cache quantized at 6-bit instead of 4-bit (copy-paste)     │ MEDIUM   │
└───┴──────────────────────────────────────────────────────────────┴──────────┘
```

---

## > PROJECT_STRUCTURE.exe

```
turboquant-node/
├── rust-bindings/              ← napi-rs Rust package
│   ├── src/lib.rs              ← NativeQuantizer: encode + innerProductEstimate
│   ├── Cargo.toml              ← depends on RecursiveIntell/turbo-quant
│   └── index.d.ts              ← TypeScript types (napi-rs generated)
├── examples/
│   ├── compressed-search.ts    ← two-stage pre-filter + rerank
│   └── backfill.ts             ← re-encode existing embeddings
├── mlx-kv/
│   ├── patches/
│   │   ├── cache_manager.py    ← HybridCache: fp16 window + compressed store
│   │   ├── qwen3_attention.py  ← MonkeyPatch for Qwen3Attention.forward
│   │   └── quantizers.py       ← Lloyd-Max 4-bit + 6-bit codebooks
│   └── tests/
│       ├── conftest.py         ← warmup_server fixture
│       ├── test_cache_manager.py   ← unit tests (all 3 bugs covered)
│       └── test_needle.py      ← needle-in-haystack integration tests
└── research/
    └── FINDINGS.md             ← full research writeup
```

---

<div align="center">

<br/>

```
┌──────────────────────────────────────────────────────────────────┐
│  Built in Sydney · Part of the Theorex multi-agent memory system │
│  5 repos evaluated · 7 findings · 3 bugs fixed · 1260 tests pass │
└──────────────────────────────────────────────────────────────────┘
```

<br/>

MIT License · Built on [RecursiveIntell/turbo-quant](https://github.com/RecursiveIntell/turbo-quant)

<br/>

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2a1400,50:1a0d00,100:0a0a0a&height=120&section=footer&text=COMPRESS+OR+CRAWL&fontSize=22&fontColor=ff8800&animation=fadeIn&fontAlignY=65" width="100%"/>

</div>
