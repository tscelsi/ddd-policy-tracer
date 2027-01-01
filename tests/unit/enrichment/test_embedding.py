"""Verify that the shared embedding model is used safely."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from ddd_policy_tracer.enrichment import embedding


class SlowModel:
    """Record how many callers are encoding at once."""

    def __init__(self, name: str) -> None:
        """Start idle."""
        self.running = 0
        self.most = 0

    def encode(self, text: object, *, prompt_name: str) -> np.ndarray:
        """Take long enough for another caller to overlap."""
        self.running += 1
        self.most = max(self.most, self.running)
        time.sleep(0.02)
        self.running -= 1
        return np.zeros(2)


def test_requests_take_turns_with_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Encode one request at a time, since overlapping ones crash a Mac's GPU."""
    monkeypatch.setattr(embedding, "SentenceTransformer", SlowModel)
    service = embedding.EmbeddingService()

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(service.embed_one, ["a", "b", "c", "d"]))

    assert service.model.most == 1
