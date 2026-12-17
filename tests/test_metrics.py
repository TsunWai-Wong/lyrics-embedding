"""Tests for ranking songs and the search metrics, on a hand-made example."""

import math

import numpy as np
import pytest

from lyrics_embedding.evaluate import compute_metrics, rank_songs


def test_rank_songs() -> None:
    """Each request's song ranks after the songs that score higher."""
    songs = np.eye(4, dtype=np.float32)
    requests = np.array(
        [[0.9, 0.1, 0.2, 0.0], [0.8, 0.45, 0.5, 0.4], [0.2, 0.7, 0.6, 0.1]],
        dtype=np.float32,
    )
    ranks = rank_songs(requests, songs, np.array([0, 1, 2]))
    assert ranks.tolist() == [1, 3, 2]


def test_compute_metrics() -> None:
    """Ranks 1, 3 and 2 give the hand-computed hit@k, MRR and nDCG."""
    metrics = compute_metrics(np.array([1, 3, 2]), max_k=4)
    assert metrics.hit == pytest.approx({1: 1 / 3, 2: 2 / 3, 3: 1.0, 4: 1.0})
    assert metrics.mrr == pytest.approx((1 + 1 / 3 + 1 / 2) / 3)
    assert metrics.ndcg == pytest.approx((1 + 1 / 2 + 1 / math.log2(3)) / 3)


def test_rank_songs_nan() -> None:
    """A request whose song scores NaN ranks last, and a NaN song never outranks a real one."""
    songs = np.array([[1, 0], [np.nan, np.nan], [0, 1]], dtype=np.float32)
    requests = np.array([[1, 0], [1, 0], [np.nan, np.nan]], dtype=np.float32)
    ranks = rank_songs(requests, songs, np.array([0, 1, 2]))
    assert ranks.tolist() == [1, 3, 3]
