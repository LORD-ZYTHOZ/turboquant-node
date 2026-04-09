"""
Tests for HybridCache — focus on the three bugs found in production.
"""

import pytest
import numpy as np
import mlx.core as mx

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from patches.cache_manager import HybridCache, BatchSizeMismatchError


def make_kv(batch=1, heads=2, seq=1, head_dim=4, val=0.0):
    data = np.full((batch, heads, seq, head_dim), val, dtype=np.float32)
    return mx.array(data), mx.array(data)


class TestWindowEviction:
    def test_no_eviction_within_window(self):
        cache = HybridCache(num_heads=2, head_dim=4, window_size=4)
        for i in range(4):
            k, v = make_kv(val=float(i))
            cache.update_and_fetch(k, v)
        assert len(cache._compressed) == 0
        assert len(cache._window_k) == 4

    def test_eviction_at_window_overflow(self):
        cache = HybridCache(num_heads=2, head_dim=4, window_size=4)
        for i in range(5):
            k, v = make_kv(val=float(i))
            cache.update_and_fetch(k, v)
        # One token should be evicted to compressed store
        assert len(cache._compressed) == 1
        assert len(cache._window_k) == 4

    def test_context_length_grows_beyond_window(self):
        cache = HybridCache(num_heads=2, head_dim=4, window_size=4)
        for i in range(10):
            k, v = make_kv(val=float(i))
            k_ctx, v_ctx = cache.update_and_fetch(k, v)
        assert k_ctx.shape[2] == 10  # full context visible


class TestLargePrefillBug1:
    """
    Bug 1: When prefill > window_size, the fix must preserve recent tokens in fp16.
    Before the fix, the entire prefill chunk was compressed, including recent tokens.
    """

    def test_large_prefill_keeps_recent_tokens_in_window(self):
        window = 4
        cache = HybridCache(num_heads=2, head_dim=4, window_size=window)

        # Prefill with 10 tokens in one shot
        k_big = mx.array(np.random.randn(1, 2, 10, 4).astype(np.float32))
        v_big = mx.array(np.random.randn(1, 2, 10, 4).astype(np.float32))
        cache.update_and_fetch(k_big, v_big)

        # The most recent `window` tokens must be in the fp16 window (not compressed)
        assert len(cache._window_k) == window
        assert len(cache._compressed) == 10 - window

    def test_large_prefill_splits_chunk_not_whole_evict(self):
        """The compressed store should contain exactly the oldest tokens."""
        window = 3
        cache = HybridCache(num_heads=2, head_dim=4, window_size=window)

        # Prefill 6 tokens
        vals = np.arange(6, dtype=np.float32)
        k_big = mx.array(np.stack([np.full((2, 4), v) for v in vals])[None])  # (1,2,6,4)
        v_big = k_big
        cache.update_and_fetch(k_big, v_big)

        # 3 oldest should be compressed, 3 newest in window
        assert len(cache._compressed) == 3
        assert len(cache._window_k) == 3


class TestBatchSizeMismatchBug2:
    """
    Bug 2: batch dimension growing mid-decode must raise BatchSizeMismatchError.
    """

    def test_consistent_batch_size_ok(self):
        cache = HybridCache(num_heads=2, head_dim=4, window_size=8)
        for _ in range(3):
            k, v = make_kv(batch=1)
            cache.update_and_fetch(k, v)  # should not raise

    def test_batch_size_growth_raises(self):
        cache = HybridCache(num_heads=2, head_dim=4, window_size=8)
        k, v = make_kv(batch=1)
        cache.update_and_fetch(k, v)

        # Simulate second request joining (B=2)
        k2, v2 = make_kv(batch=2)
        with pytest.raises(BatchSizeMismatchError):
            cache.update_and_fetch(k2, v2)

    def test_reset_clears_batch_size(self):
        cache = HybridCache(num_heads=2, head_dim=4, window_size=8)
        k, v = make_kv(batch=1)
        cache.update_and_fetch(k, v)
        cache.reset()

        # After reset, B=2 should work
        k2, v2 = make_kv(batch=2)
        cache.update_and_fetch(k2, v2)  # should not raise


class TestV4V6AsymmetryBug3:
    """
    Bug 3: Values must use 4-bit codebook, not 6-bit.
    """

    def test_compressed_block_uses_correct_bit_widths(self):
        from patches.quantizers import LLOYD_MAX_4BIT, LLOYD_MAX_6BIT

        cache = HybridCache(num_heads=2, head_dim=4, window_size=1)

        # Force eviction: add 2 tokens with window_size=1
        k1, v1 = make_kv(val=1.5)
        k2, v2 = make_kv(val=-0.5)
        cache.update_and_fetch(k1, v1)
        cache.update_and_fetch(k2, v2)

        assert len(cache._compressed) == 1
        block = cache._compressed[0]

        # Key indices should be valid 6-bit codebook indices (0..63)
        assert block.k_indices.max() < len(LLOYD_MAX_6BIT), "Key uses wrong codebook"
        # Value indices should be valid 4-bit codebook indices (0..15)
        assert block.v_indices.max() < len(LLOYD_MAX_4BIT), "Value uses wrong codebook (Bug 3)"


class TestContextReconstruction:
    def test_output_shape_matches_total_tokens(self):
        cache = HybridCache(num_heads=2, head_dim=4, window_size=4)
        for i in range(6):
            k, v = make_kv(val=float(i))
            k_ctx, v_ctx = cache.update_and_fetch(k, v)

        assert k_ctx.shape == (1, 2, 6, 4)
        assert v_ctx.shape == (1, 2, 6, 4)

    def test_reset_empties_cache(self):
        cache = HybridCache(num_heads=2, head_dim=4, window_size=4)
        for _ in range(6):
            k, v = make_kv()
            cache.update_and_fetch(k, v)
        cache.reset()
        assert cache.token_count() == 0
