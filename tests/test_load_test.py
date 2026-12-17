"""Tests for the load test, with fake servers in place of vLLM."""

import asyncio
import json
from collections.abc import Callable
from functools import partial

import httpx
import numpy as np
import pytest
from numpy.typing import NDArray

from lyrics_embedding.config import Settings
from lyrics_embedding.data import load_examples, load_songs
from lyrics_embedding.evaluate import Encode, score_model
from lyrics_embedding.model import load_model
from serving.client import encode_served
from serving.load_test import LevelResult, measure_level, measure_levels, score_served


def _answer(request: httpx.Request) -> httpx.Response:
    """Answer any embedding request with a one-number vector per text."""
    texts = json.loads(request.content)["input"]
    return httpx.Response(200, json={"data": [{"embedding": [1.0]} for _ in texts]})


def test_score_served(
    small_settings: Settings,
    reference: Encode,
    fake_server: Callable[[Encode], httpx.Client],
) -> None:
    """Served vectors equal to the model's score as `evaluate.py` does, with no NaN."""
    with fake_server(reference) as client:
        served = partial(
            encode_served,
            client,
            small_settings.name,
            batch_size=small_settings.encode_batch_size,
        )
        metrics, nan_vectors = score_served(small_settings, served)
    model = load_model(small_settings)
    assert metrics == score_model(model, small_settings, "validation")
    assert nan_vectors == 0


def test_score_served_counts_nan(
    small_settings: Settings, fake_server: Callable[[Encode], httpx.Client]
) -> None:
    """Every NaN song and request vector is counted, and every request's song ranks last."""

    def encode_nan(texts: list[str], max_length: int) -> NDArray[np.float32]:
        """Return a NaN vector for each text."""
        return np.full((len(texts), 4), np.nan, dtype=np.float32)

    with fake_server(encode_nan) as client:
        served = partial(
            encode_served,
            client,
            small_settings.name,
            batch_size=small_settings.encode_batch_size,
        )
        metrics, nan_vectors = score_served(small_settings, served)
    songs = len(load_songs(small_settings))
    requests = len(load_examples(small_settings, "validation"))
    assert nan_vectors == songs + requests
    assert metrics.mrr == pytest.approx(1 / songs)


@pytest.mark.parametrize("concurrency", [1, 3])
def test_measure_level(concurrency: int) -> None:
    """At most `concurrency` requests wait at once, and each text goes in its own request."""
    texts = ["a", "b", "c", "d", "e", "f"]
    sent = []
    in_flight = 0
    most_in_flight = 0

    async def answer(request: httpx.Request) -> httpx.Response:
        """Note what is in flight, wait a little, then answer."""
        nonlocal in_flight, most_in_flight
        in_flight += 1
        most_in_flight = max(most_in_flight, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        sent.append(json.loads(request.content)["input"])
        return _answer(request)

    async def run() -> LevelResult:
        """Measure one level against the fake server."""
        transport = httpx.MockTransport(answer)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://vllm"
        ) as client:
            return await measure_level(client, "run", texts, 8, concurrency)

    result = asyncio.run(run())
    assert most_in_flight == concurrency
    assert sorted(sent) == [[text] for text in texts]
    assert 10 <= result.request_ms.p50 <= result.request_ms.p95
    assert result.requests_per_second > 0


def test_measure_levels(tiny_settings: Settings) -> None:
    """Each level sends `requests_per_level` requests, repeating the validation requests."""
    serve = tiny_settings.serve
    assert serve is not None
    sent = []

    def answer(request: httpx.Request) -> httpx.Response:
        """Note the text and answer."""
        sent.extend(json.loads(request.content)["input"])
        return _answer(request)

    async def run() -> dict[int, LevelResult]:
        """Measure every level against the fake server."""
        transport = httpx.MockTransport(answer)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://vllm"
        ) as client:
            return await measure_levels(client, tiny_settings, serve)

    levels = asyncio.run(run())
    requests = [
        example.request for example in load_examples(tiny_settings, "validation")
    ]
    assert serve.requests_per_level > len(requests)
    assert list(levels) == serve.concurrency_levels
    assert len(sent) == len(serve.concurrency_levels) * serve.requests_per_level
    assert set(sent) == set(requests)
