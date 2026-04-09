"""
Needle-in-a-haystack tests for the TurboQuant MLX KV cache.

These tests spin up the real mlx-lm server with the patched Qwen3 attention
and verify the model can recall a specific fact buried in a long context.

Prerequisites:
  - mlx-lm server running: `mlx_lm.server --model mlx-community/Qwen3-32B-Instruct-4bit`
  - Environment variable MLX_SERVER_URL set (default: http://localhost:8082)
  - Run AFTER unit tests (these are slow, ~30s each)

Usage:
  pytest tests/test_needle.py -v --server-url http://localhost:8082
"""

import pytest
import requests
import os


SERVER_URL = os.environ.get("MLX_SERVER_URL", "http://localhost:8082")


def generate(prompt: str, max_tokens: int = 50, server_url: str = SERVER_URL) -> str:
    resp = requests.post(
        f"{server_url}/v1/completions",
        json={"prompt": prompt, "max_tokens": max_tokens},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["text"]


def build_haystack(needle: str, context_tokens: int, position: str = "middle") -> str:
    """Build a prompt with a needle fact buried in filler text."""
    filler_sentence = "The quick brown fox jumped over the lazy dog. " * 10
    approx_tokens_per_sentence = 50

    total_sentences = context_tokens // approx_tokens_per_sentence
    half = total_sentences // 2

    if position == "middle":
        return (filler_sentence * half) + needle + " " + (filler_sentence * half)
    elif position == "end":
        return (filler_sentence * total_sentences) + needle
    else:
        return needle + " " + (filler_sentence * total_sentences)


class TestNeedleRecall:
    """Each test checks that the model can recall the needle after long context."""

    def test_baseline_short_context(self, warmup_server):
        """Sanity check — recall works at short context (no compression pressure)."""
        prompt = (
            "Remember this fact: The secret code is ALPHA-7. "
            "Now answer: What is the secret code?"
        )
        output = generate(prompt, server_url=warmup_server)
        assert "ALPHA" in output or "alpha" in output.lower(), (
            f"Baseline failed. Output: {output!r}"
        )

    def test_needle_at_2k_tokens(self, warmup_server):
        """Recall a fact buried at the midpoint of a ~2000 token context."""
        needle = "IMPORTANT FACT: The password is ZETA-99."
        context = build_haystack(needle, context_tokens=2000, position="middle")
        prompt = context + "\n\nQuestion: What is the password?\nAnswer:"

        output = generate(prompt, max_tokens=20, server_url=warmup_server)
        assert "ZETA" in output or "zeta" in output.lower(), (
            f"2K needle test failed. Output: {output!r}"
        )

    def test_needle_at_4k_tokens(self, warmup_server):
        """Recall a fact at ~4000 tokens — tests compressed long-term retrieval."""
        needle = "CRITICAL: The agent ID is FOXTROT-12."
        context = build_haystack(needle, context_tokens=4000, position="middle")
        prompt = context + "\n\nQuestion: What is the agent ID?\nAnswer:"

        output = generate(prompt, max_tokens=20, server_url=warmup_server)
        assert "FOXTROT" in output or "foxtrot" in output.lower(), (
            f"4K needle test failed. Output: {output!r}"
        )
