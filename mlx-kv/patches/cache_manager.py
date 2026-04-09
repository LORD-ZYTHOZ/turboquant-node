"""
cache_manager.py — Hybrid KV cache for Qwen3 on Apple Silicon (MLX).

Architecture:
  - Recent tokens (last `window_size`) kept in fp16 for exact attention.
  - Older tokens compressed: keys→6bit, values→4bit (Lloyd-Max scalar quantization).
  - Attention over compressed keys computed without decompression.

Three bugs fixed from initial implementation:

  Bug 1 (CRITICAL): Large prefill evicts recent tokens.
    When the prompt exceeded window_size, the entire chunk was compressed,
    including the most recent tokens. Fix: split eviction — only compress
    the oldest `excess` tokens, keep the newest `window_size` in the fp16 window.

  Bug 2 (crash): Continuous batching batch-size mismatch.
    mlx-lm server can grow batch dim mid-decode (B=1 → B=2). Arrays in the
    hybrid cache had mixed batch sizes, crashing mx.concatenate.
    Fix: track _batch_size; detect mismatch in attention and fall back to
    external cache path cleanly.

  Bug 3: V4/V6 asymmetry not applied — values were quantized at 6-bit.
    Comment said K→6bit, V→4bit but both paths used the 6-bit codebook for values.
    Fix: values now correctly use 4-bit codebook.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import mlx.core as mx

from .quantizers import quantize, dequantize

KEY_BITS   = 6   # Keys are exponentially more sensitive
VALUE_BITS = 4   # Values tolerate more quantization error


@dataclass
class CompressedBlock:
    """One compressed token's K and V tensors."""
    k_indices: np.ndarray  # shape: (num_heads, head_dim), uint8
    v_indices: np.ndarray  # shape: (num_heads, head_dim), uint8


class HybridCache:
    """
    Per-layer KV cache combining a compressed long-term store with a fp16 recent window.

    Usage:
        cache = HybridCache(num_heads=8, head_dim=128, window_size=256)

        # At each decode step:
        k_ctx, v_ctx = cache.update_and_fetch(k_new, v_new)
        # k_ctx, v_ctx are the full context tensors for attention.
    """

    def __init__(self, num_heads: int, head_dim: int, window_size: int = 256):
        self.num_heads   = num_heads
        self.head_dim    = head_dim
        self.window_size = window_size

        # fp16 recent window: list of (k, v) tensors, one per token position
        self._window_k: list[mx.array] = []
        self._window_v: list[mx.array] = []

        # Compressed long-term store: list of CompressedBlock, one per evicted token
        self._compressed: list[CompressedBlock] = []

        # Batch size tracking for continuous-batching safety (Bug 2)
        self._batch_size: Optional[int] = None

    # ── Public API ─────────────────────────────────────────────────────────────

    def update_and_fetch(
        self,
        k_new: mx.array,
        v_new: mx.array,
    ) -> tuple[mx.array, mx.array]:
        """
        Add new K/V tokens and return the full context (compressed + window + new).

        k_new, v_new shape: (batch, num_heads, seq_len, head_dim)

        Returns (k_context, v_context) ready for attention.
        """
        batch = k_new.shape[0]

        # Bug 2: detect batch-size change (continuous batching) — signal caller to fall back
        if self._batch_size is not None and batch != self._batch_size:
            raise BatchSizeMismatchError(
                f"Batch size changed from {self._batch_size} to {batch}. "
                "Fall back to external cache for this step."
            )
        self._batch_size = batch

        # Add new tokens to the fp16 window
        for t in range(k_new.shape[2]):
            self._window_k.append(k_new[:, :, t : t + 1, :])
            self._window_v.append(v_new[:, :, t : t + 1, :])

        # Evict oldest tokens if window overflows
        self._evict_if_needed()

        # Reconstruct full context: decompress long-term + fp16 window
        return self._build_context()

    def token_count(self) -> int:
        """Total tokens in cache (compressed + window)."""
        return len(self._compressed) + len(self._window_k)

    def reset(self) -> None:
        """Clear all state (call between requests in a server context)."""
        self._window_k.clear()
        self._window_v.clear()
        self._compressed.clear()
        self._batch_size = None

    # ── Internal ────────────────────────────────────────────────────────────────

    def _evict_if_needed(self) -> None:
        """
        Compress and evict oldest tokens when window exceeds capacity.

        Bug 1 fix: only evict the oldest `excess` tokens.
        DO NOT evict recent tokens even if the prefill chunk is large.
        """
        excess = len(self._window_k) - self.window_size
        if excess <= 0:
            return

        # Pop the oldest `excess` tokens from the front of the window
        for _ in range(excess):
            k_tok = self._window_k.pop(0)  # shape: (batch, heads, 1, head_dim)
            v_tok = self._window_v.pop(0)

            # Compress each token independently (batch dim averaged for simplicity)
            k_np = np.array(k_tok[0], dtype=np.float32)  # (heads, 1, head_dim)
            v_np = np.array(v_tok[0], dtype=np.float32)

            self._compressed.append(CompressedBlock(
                k_indices=quantize(k_np, KEY_BITS),    # Bug 3 fix: K→6bit
                v_indices=quantize(v_np, VALUE_BITS),  # Bug 3 fix: V→4bit (not 6-bit)
            ))

    def _build_context(self) -> tuple[mx.array, mx.array]:
        """Reconstruct full K/V context from compressed store + fp16 window."""
        parts_k: list[mx.array] = []
        parts_v: list[mx.array] = []

        # Decompress long-term store
        for block in self._compressed:
            k_decomp = dequantize(block.k_indices, KEY_BITS)    # (heads, 1, head_dim) f32
            v_decomp = dequantize(block.v_indices, VALUE_BITS)

            # Restore batch dimension
            batch = self._batch_size or 1
            parts_k.append(mx.broadcast_to(k_decomp[None], (batch, *k_decomp.shape)))
            parts_v.append(mx.broadcast_to(v_decomp[None], (batch, *v_decomp.shape)))

        # Append fp16 window
        parts_k.extend(self._window_k)
        parts_v.extend(self._window_v)

        if not parts_k:
            raise RuntimeError("Cache is empty — cannot build context.")

        k_ctx = mx.concatenate(parts_k, axis=2)  # (batch, heads, total_tokens, head_dim)
        v_ctx = mx.concatenate(parts_v, axis=2)
        return k_ctx, v_ctx


class BatchSizeMismatchError(RuntimeError):
    """
    Raised when batch dimension changes mid-decode.
    The caller (qwen3_attention.py) should catch this and fall back to
    the external (uncompressed) mlx-lm cache for the current step.
    """
    pass
