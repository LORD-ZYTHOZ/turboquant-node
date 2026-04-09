# turbo-kv — TurboQuant KV Cache for Qwen3 on Apple Silicon

Compresses Qwen3's KV cache using asymmetric scalar quantization (K→6bit, V→4bit),
expanding effective context from ~32k to ~128k tokens within the same RAM envelope on M-series Macs.

## Architecture

```
Recent tokens (last N)  →  fp16 window  (exact attention)
Older tokens            →  compressed store  (K→6bit, V→4bit Lloyd-Max)
                            ↑ attention computed directly, no decompression
```

## Prerequisites

```bash
pip install mlx-lm requests pytest numpy
# Model (4-bit quantised, fits on 32GB M-series)
mlx_lm.convert --hf-path Qwen/Qwen3-32B-Instruct --quantize --q-bits 4 \
  --mlx-path mlx-community/Qwen3-32B-Instruct-4bit
```

## Usage

```python
import mlx_lm
from patches.cache_manager import HybridCache
from patches.qwen3_attention import install_caches, patch_qwen3_attention

model, tokenizer = mlx_lm.load("mlx-community/Qwen3-32B-Instruct-4bit")

# Install caches and patch attention layers
caches = install_caches(model, window_size=256)
patch_qwen3_attention(model)

# Generate as normal — KV compression happens transparently
response = mlx_lm.generate(model, tokenizer, prompt="Your prompt here", max_tokens=500)
print(response)
```

## Running Tests

```bash
# Unit tests (fast, no server needed)
pytest tests/test_cache_manager.py -v

# Needle tests (requires running server)
mlx_lm.server --model mlx-community/Qwen3-32B-Instruct-4bit --port 8082 &
pytest tests/test_needle.py -v
```

## Bugs Found & Fixed

See the main [RESEARCH.md](../research/FINDINGS.md) for full details on the three bugs
we found and fixed during production testing.

| Bug | Severity | Description |
|-----|----------|-------------|
| Large prefill evicts recent tokens | CRITICAL | Entire prefill chunk was compressed; fix: split eviction |
| Batch-size mismatch crash | HIGH | mlx-lm server grows batch dim mid-decode; fix: detect + fallback |
| V uses 6-bit instead of 4-bit | MEDIUM | Values used wrong codebook; fix: K→6bit, V→4bit |
