"""
conftest.py — Pytest fixtures for mlx-kv tests.

The warmup_server fixture is non-autouse — only needle tests that spin up
the actual mlx-lm server need to request it. Unit tests run in ~1s without it.
"""

import pytest
import time
import requests
import subprocess
import os


@pytest.fixture(scope="session")
def warmup_server():
    """
    Ensure the mlx-lm server is warm before needle tests.

    MLX uses lazy evaluation — the first inference request produces garbage output
    because the model hasn't been fully initialized yet. This fixture sends a
    throwaway prompt to trigger full initialization before the real tests run.

    Assumes the server is already running at localhost:8082 (start it separately
    with `mlx_lm.server --model ...` before running needle tests).
    """
    server_url = os.environ.get("MLX_SERVER_URL", "http://localhost:8082")

    # Wait for server to be ready
    for _ in range(30):
        try:
            resp = requests.post(
                f"{server_url}/v1/completions",
                json={"prompt": "ping", "max_tokens": 1},
                timeout=5,
            )
            if resp.status_code == 200:
                break
        except Exception:
            pass
        time.sleep(1)
    else:
        pytest.skip("mlx-lm server not available at {server_url}")

    # Warmup request — discard output
    requests.post(
        f"{server_url}/v1/completions",
        json={"prompt": "What is 1+1?", "max_tokens": 5},
        timeout=30,
    )

    yield server_url
