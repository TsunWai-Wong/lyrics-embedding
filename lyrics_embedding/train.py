"""Train the embedding model on the in-batch and graded losses."""

import torch
import torch.nn.functional as F
from torch import Tensor

from lyrics_embedding.config import PairsSettings
from lyrics_embedding.data import PairGroup


def compute_loss(similarities: Tensor, targets: Tensor, temperature: float) -> Tensor:
    """Return the cross-entropy of each row's similarities against its targets.

    Args:
        similarities: Cosine similarities, one row per query.
        targets: Target probabilities, the same shape as `similarities`.
        temperature: `train.temperature`. The similarities are divided by it.

    Returns:
        The mean cross-entropy over the rows.
    """
    return F.cross_entropy(similarities / temperature, targets)


def build_inbatch_targets(size: int) -> Tensor:
    """Return targets that put 100% on each request's own song.

    Args:
        size: The number of requests in the batch.

    Returns:
        A `size` × `size` table with ones on the diagonal.
    """
    return torch.eye(size)


def build_graded_targets(groups: list[PairGroup], pairs: PairsSettings) -> Tensor:
    """Return targets spread over each anchor's candidates by their scores.

    Each candidate's three scores are combined into a weighted mean with
    `pairs.score_weights`, divided by `pairs.target_temperature` and passed
    through softmax.

    Args:
        groups: The anchors. Each needs the same number of candidates.
        pairs: The run's `pairs` settings.

    Returns:
        One row per anchor, one column per candidate, in `candidates` order.
    """
    weights = pairs.score_weights
    total = weights.semantic + weights.emotional + weights.thematic
    scores = torch.tensor(
        [
            [
                (
                    weights.semantic * candidate.semantic
                    + weights.emotional * candidate.emotional
                    + weights.thematic * candidate.thematic
                )
                / total
                for candidate in group.candidates
            ]
            for group in groups
        ]
    )
    return torch.softmax(scores / pairs.target_temperature, dim=1)


def combine_losses(inbatch: Tensor, graded: Tensor, weight: float) -> Tensor:
    """Return the total loss, `inbatch + weight × graded`.

    Args:
        inbatch: The in-batch loss.
        graded: The graded loss.
        weight: `pairs.weight`.

    Returns:
        The total loss.
    """
    return inbatch + weight * graded
