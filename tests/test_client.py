"""Tests for the served-vector check, with a fake server in place of vLLM."""

from collections.abc import Callable
from functools import partial

import httpx
import numpy as np
import pytest
from numpy.typing import NDArray

from lyrics_embedding.config import Settings
from lyrics_embedding.evaluate import Encode
from serving.client import check_server, encode_served


def test_encode_served_batches(
    reference: Encode, fake_server: Callable[[Encode], httpx.Client]
) -> None:
    """Texts go in batches of `batch_size`, and come back in order."""
    texts = ["a", "bb bb", "c", "dd dd dd", "e"]
    sizes = []

    def encode(batch: list[str], max_length: int) -> NDArray[np.float32]:
        """Note the batch size and encode the batch."""
        sizes.append(len(batch))
        return reference(batch, max_length)

    with fake_server(encode) as client:
        vectors = encode_served(client, "run", texts, 8, batch_size=2)
    assert sizes == [2, 2, 1]
    np.testing.assert_allclose(vectors, reference(texts, 8), atol=1e-5)


def test_check_server_passes(
    tiny_settings: Settings,
    reference: Encode,
    fake_server: Callable[[Encode], httpx.Client],
) -> None:
    """Served vectors equal to the reference ones pass."""
    assert tiny_settings.serve is not None
    with fake_server(reference) as client:
        served = partial(
            encode_served,
            client,
            tiny_settings.name,
            batch_size=tiny_settings.encode_batch_size,
        )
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
    fake_server: Callable[[Encode], httpx.Client],
    spoil: Callable[[NDArray[np.float32]], NDArray[np.float32]],
) -> None:
    """Served vectors that point elsewhere or hold NaN fail."""
    assert tiny_settings.serve is not None
    with fake_server(
        lambda texts, max_length: spoil(reference(texts, max_length))
    ) as client:
        served = partial(
            encode_served,
            client,
            tiny_settings.name,
            batch_size=tiny_settings.encode_batch_size,
        )
        with pytest.raises(ValueError, match="don't match"):
            check_server(tiny_settings, tiny_settings.serve, served, reference)
