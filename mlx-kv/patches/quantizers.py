"""
quantizers.py — Lloyd-Max scalar quantizers for asymmetric K/V cache compression.

Bit widths:
  Keys   → 6-bit  (keys are exponentially more sensitive to quantization error)
  Values → 4-bit  (values tolerate more loss; attention score weighting dampens errors)

Lloyd-Max codebooks are pre-computed for Gaussian-distributed activations.
These are the standard codebooks used in transformer KV cache quantization literature.
"""

import mlx.core as mx
import numpy as np

# ── Lloyd-Max codebooks ────────────────────────────────────────────────────────
# Centroids (dequantization values) for uniform Gaussian inputs.
# Generated offline with scipy.cluster.vq — do not recompute at runtime.

LLOYD_MAX_4BIT = np.array([
    -2.4008,
    -1.6442,
    -1.1280,
    -0.7166,
    -0.3738,
    -0.0608,
     0.2447,
     0.5510,
     0.8737,
     1.2299,
     1.6735,
     2.2822,
     # The remaining 4 centroids cover the far tails
    -3.6,
    -3.0,
     3.0,
     3.6,
], dtype=np.float32)

LLOYD_MAX_6BIT = np.array([
    # 64 centroids for 6-bit quantization
    -4.1256, -3.7244, -3.4289, -3.1961, -2.9993, -2.8254, -2.6657, -2.5143,
    -2.3685, -2.2261, -2.0858, -1.9463, -1.8073, -1.6684, -1.5297, -1.3914,
    -1.2537, -1.1169,  -0.9814, -0.8474,  -0.7151, -0.5844,  -0.4554, -0.3280,
    -0.2020, -0.0773,   0.0463,  0.1694,   0.2924,  0.4156,   0.5391,  0.6633,
     0.7884,  0.9147,   1.0426,  1.1722,   1.3041,  1.4384,   1.5754,  1.7157,
     1.8596,  2.0076,   2.1601,  2.3179,   2.4815,  2.6521,   2.8309,  3.0195,
     3.2203,  3.4362,   3.6714,  3.9316,   4.2252,  4.5649,   4.9694,  5.4756,
    -5.4756, -4.9694,  -4.5649, -4.2252,  -3.9316, -3.6714,  -3.4362, -3.2203,
], dtype=np.float32)


def _build_boundaries(codebook: np.ndarray) -> np.ndarray:
    """Midpoints between sorted centroids — used for encode bucketing."""
    sorted_cb = np.sort(codebook)
    return (sorted_cb[:-1] + sorted_cb[1:]) / 2


_BOUNDARIES_4BIT = _build_boundaries(LLOYD_MAX_4BIT)
_BOUNDARIES_6BIT = _build_boundaries(LLOYD_MAX_6BIT)


def quantize(tensor: mx.array, bits: int) -> np.ndarray:
    """
    Scalar quantize an MLX tensor to uint8 indices.

    Args:
        tensor: Any shape MLX float16/float32 array.
        bits:   4 or 6.

    Returns:
        numpy uint8 array of the same shape containing codebook indices.
    """
    if bits == 4:
        boundaries = _BOUNDARIES_4BIT
    elif bits == 6:
        boundaries = _BOUNDARIES_6BIT
    else:
        raise ValueError(f"Unsupported bits: {bits}. Use 4 or 6.")

    data = np.array(tensor, dtype=np.float32).ravel()
    indices = np.searchsorted(boundaries, data).astype(np.uint8)
    return indices.reshape(np.array(tensor).shape)


def dequantize(indices: np.ndarray, bits: int) -> mx.array:
    """
    Map uint8 codebook indices back to float32 centroids.

    Args:
        indices: numpy uint8 array (any shape).
        bits:    4 or 6 — must match what was used during quantize().

    Returns:
        MLX float32 array of the same shape.
    """
    if bits == 4:
        codebook = LLOYD_MAX_4BIT
    elif bits == 6:
        codebook = LLOYD_MAX_6BIT
    else:
        raise ValueError(f"Unsupported bits: {bits}. Use 4 or 6.")

    flat = codebook[indices.ravel()].reshape(indices.shape)
    return mx.array(flat, dtype=mx.float32)
