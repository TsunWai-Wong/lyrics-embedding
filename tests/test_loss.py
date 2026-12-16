"""Tests for the shared training loss and its two target builders."""

from itertools import permutations

import pytest
import torch

from lyrics_embedding.config import PairsSettings, ScoreWeights
from lyrics_embedding.data import Candidate, PairGroup
from lyrics_embedding.train import (
    build_graded_targets,
    build_inbatch_targets,
    combine_losses,
    compute_loss,
)


def test_graded_targets() -> None:
    """Scores of 1.0 / 0.75 / 0.1 become targets of about 84% / 16% / 0%."""
    pairs = PairsSettings(
        weight=0.5,
        target_temperature=0.15,
        score_weights=ScoreWeights(semantic=1.0, emotional=1.0, thematic=1.0),
    )
    candidates = [
        Candidate(song_id, score, score, score)
        for song_id, score in [(1, 1.0), (2, 0.75), (3, 0.1)]
    ]
    targets = build_graded_targets([PairGroup(0, candidates)], pairs)
    assert targets[0].tolist() == pytest.approx([0.84, 0.16, 0.0], abs=0.01)


def test_inbatch_targets() -> None:
    """Each request's target is its own song."""
    assert torch.equal(build_inbatch_targets([7, 8, 9]), torch.eye(3))


def test_inbatch_targets_split_repeated_song() -> None:
    """A song that is in the batch twice gets half of each of its requests' targets."""
    targets = build_inbatch_targets([7, 8, 7])
    assert targets.tolist() == [[0.5, 0, 0.5], [0, 1, 0], [0.5, 0, 0.5]]


def test_loss_lowest_on_true_pair() -> None:
    """The loss is lowest when each true pair has the highest similarity in its row."""
    similarities = torch.tensor([[0.9, 0.5, 0.1], [0.1, 0.9, 0.5], [0.5, 0.1, 0.9]])
    targets = build_inbatch_targets([0, 1, 2])
    losses = {
        order: compute_loss(similarities[:, list(order)], targets, 0.05).item()
        for order in permutations(range(3))
    }
    best = losses.pop((0, 1, 2))
    assert all(best < loss for loss in losses.values())


@pytest.mark.parametrize(("weight", "total"), [(0.0, 1.25), (0.5, 3.0)])
def test_combine_losses(weight: float, total: float) -> None:
    """The total is `inbatch + weight × graded`, so weight 0 gives the in-batch loss."""
    combined = combine_losses(torch.tensor(1.25), torch.tensor(3.5), weight)
    assert combined.item() == total
