"""
qwen3_attention.py — MonkeyPatch for Qwen3Attention to use HybridCache.

Replaces Qwen3Attention.forward with a turbo path that:
  1. Uses HybridCache (compressed long-term + fp16 recent window).
  2. Falls back to standard mlx-lm cache on batch-size mismatch (Bug 2 fix).

Tested against mlx-lm commit 29b47c5 with Qwen3-32B-Instruct-4bit.

Usage:
    from patches.cache_manager import HybridCache
    from patches.qwen3_attention import patch_qwen3_attention, install_caches

    # After loading the model:
    model = load("mlx-community/Qwen3-32B-Instruct-4bit")
    caches = install_caches(model, window_size=256)
    patch_qwen3_attention(model)
"""

from __future__ import annotations
from typing import Optional
import mlx.core as mx
import mlx.nn as nn
import math

from .cache_manager import HybridCache, BatchSizeMismatchError


def scaled_dot_product_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    mask: Optional[mx.array] = None,
) -> mx.array:
    """Standard scaled dot-product attention."""
    scale = math.sqrt(1.0 / q.shape[-1])
    scores = (q * scale) @ k.swapaxes(-2, -1)
    if mask is not None:
        scores = scores + mask
    weights = mx.softmax(scores, axis=-1)
    return weights @ v


def make_turbo_forward(layer_idx: int, hybrid_cache: HybridCache):
    """
    Return a replacement forward function for a single Qwen3Attention layer.

    The returned function matches the signature expected by mlx-lm's generate loop.
    """

    def turbo_forward(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache=None,
    ) -> mx.array:
        B, L, _ = x.shape

        queries, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        # Reshape to (B, heads, L, head_dim)
        queries = queries.reshape(B, L, self.n_heads,    self.head_dim).transpose(0, 2, 1, 3)
        keys    = keys.reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        values  = values.reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        # Apply RoPE (Qwen3 uses inherited self.rope)
        if cache is not None and hasattr(cache, "offset"):
            queries, keys = self.rope(queries, keys, offset=cache.offset)
        else:
            queries, keys = self.rope(queries, keys)

        # Try TurboQuant hybrid cache path
        turbo_active: bool = True
        try:
            k_ctx, v_ctx = hybrid_cache.update_and_fetch(keys, values)
        except BatchSizeMismatchError:
            # Bug 2 fix: batch grew mid-decode (continuous batching).
            # Disable turbo for this step and fall back to standard cache.
            turbo_active = False
            hybrid_cache.reset()

        if not turbo_active:
            # Standard mlx-lm cache path
            if cache is not None:
                keys, values = cache.update_and_fetch(keys, values)
            k_ctx, v_ctx = keys, values

        out = scaled_dot_product_attention(queries, k_ctx, v_ctx, mask=mask)

        # Reshape back to (B, L, embed_dim)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(out)

    return turbo_forward


def install_caches(model, window_size: int = 256) -> list[HybridCache]:
    """
    Create one HybridCache per transformer layer and attach to each attention module.

    Returns the list of caches (useful for resetting between requests).
    """
    caches: list[HybridCache] = []

    for layer in model.model.layers:
        attn = layer.self_attn
        cache = HybridCache(
            num_heads=attn.n_kv_heads,
            head_dim=attn.head_dim,
            window_size=window_size,
        )
        attn._hybrid_cache = cache
        caches.append(cache)

    return caches


def patch_qwen3_attention(model) -> None:
    """
    MonkeyPatch every Qwen3Attention layer in the model with the turbo forward.

    Call this AFTER install_caches() — each layer needs _hybrid_cache already set.
    """
    import types

    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        if not hasattr(attn, "_hybrid_cache"):
            raise RuntimeError(
                f"Layer {i} has no _hybrid_cache. Call install_caches() first."
            )
        cache = attn._hybrid_cache
        attn.forward = types.MethodType(make_turbo_forward(i, cache), attn)


def reset_all_caches(model) -> None:
    """Reset all HybridCache instances — call between requests in a server."""
    for layer in model.model.layers:
        if hasattr(layer.self_attn, "_hybrid_cache"):
            layer.self_attn._hybrid_cache.reset()
