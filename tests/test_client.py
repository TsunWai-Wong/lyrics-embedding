"""Tests for the served-vector check, with a fake server in place of vLLM."""

import json
from collections.abc import Callable
from functools import partial

import httpx
import numpy as np
import pytest
from numpy.typing import NDArray

from lyrics_embedding.config import Settings
from lyrics_embedding.evaluate import Encode
from lyrics_embedding.model import encode_texts, load_model
from serving.client import check_server, encode_served


@pytest.fixture
def reference(tiny_settings: Settings) -> Encode:
    """Encode texts with the tiny model, as `evaluate.py` does."""
    model = load_model(tiny_settings)
    return partial(encode_texts, model, batch_size=tiny_settings.encode_batch_size)


def _serve(encode: Encode) -> httpx.Client:
    """Return a client whose fake server answers `/v1/embeddings` with `encode`."""

    def answer(request: httpx.Request) -> httpx.Response:
        """Encode the request's texts, cut as the request asks."""
        body = json.loads(request.content)
        vectors = encode(body["input"], body["truncate_prompt_tokens"])
        data = [{"embedding": vector.tolist()} for vector in vectors]
        # json.dumps writes NaN, which vLLM's answer could hold.
        return httpx.Response(200, content=json.dumps({"data": data}))

    return httpx.Client(transport=httpx.MockTransport(answer), base_url="http://vllm")


def test_check_server_passes(tiny_settings: Settings, reference: Encode) -> None:
    """Served vectors equal to the reference ones pass."""
    assert tiny_settings.serve is not None
    with _serve(reference) as client:
        served = partial(encode_served, client, tiny_settings.name)
        check = check_server(tiny_settings, tiny_settings.serve, served, reference)
    assert check.nan_vectors == 0


@pytest.mark.parametrize(
    "spoil",
    [np.negative, lambda vectors: np.full_like(vectors, np.nan)],
    ids=["flipped", "nan"],
)
def test_check_server_fails(
    tiny_settings: Settings,
    reference: Encode,
    spoil: Callable[[NDArray[np.float32]], NDArray[np.float32]],
) -> None:
    """Served vectors that point elsewhere or hold NaN fail."""
    assert tiny_settings.serve is not None
    with _serve(
        lambda texts, max_length: spoil(reference(texts, max_length))
    ) as client:
        served = partial(encode_served, client, tiny_settings.name)
        with pytest.raises(ValueError, match="don't match"):
            check_server(tiny_settings, tiny_settings.serve, served, reference)
