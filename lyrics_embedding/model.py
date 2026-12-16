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

    Texts are batched by length, so little padding is wasted. On MPS the
    cache is emptied after each batch: it keeps buffers for every new input
    shape and otherwise runs an 8 GB Mac out of memory.

    Args:
        model: The embedding model.
        texts: Texts that already have their prefix.
        max_length: The most tokens read from each text; the rest is cut.
        batch_size: How many texts go through the model at once.

    Returns:
        One row per text, in the order of `texts`.
    """
    model.max_seq_length = max_length
    order = np.argsort([len(text) for text in texts])
    batches = []
    for start in range(0, len(texts), batch_size):
        batch = [texts[i] for i in order[start : start + batch_size]]
        batches.append(model.encode(batch, normalize_embeddings=True))
        if model.device.type == "mps":
            torch.mps.empty_cache()
    return np.concatenate(batches)[np.argsort(order)]
