"""Load the embedding model and turn texts into vectors."""

import numpy as np
import torch
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

from lyrics_embedding.config import Settings


def load_model(settings: Settings) -> SentenceTransformer:
    """Load the base model in `model.dtype`, on the GPU or MPS when there is one.

    Args:
        settings: The run's settings.

    Returns:
        The model. It mean-pools and normalizes, and adds no prefix of its own.
    """
    token = settings.hf_token.get_secret_value() if settings.hf_token else None
    return SentenceTransformer(
        settings.model.base,
        model_kwargs={"dtype": getattr(torch, settings.model.dtype)},
        token=token,
    )


def encode_texts(
    model: SentenceTransformer, texts: list[str], max_length: int, batch_size: int
) -> NDArray[np.float32]:
    """Encode texts into unit-length vectors.

    Args:
        model: The embedding model.
        texts: Texts that already have their prefix.
        max_length: The most tokens read from each text; the rest is cut.
        batch_size: How many texts go through the model at once.

    Returns:
        One row per text.
    """
    model.max_seq_length = max_length
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True)
