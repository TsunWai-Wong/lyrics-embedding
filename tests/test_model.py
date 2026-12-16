"""Test adding, merging and saving LoRA on a tiny random copy of the smoke model."""

import re
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from lyrics_embedding.config import Settings
from lyrics_embedding.model import (
    add_lora,
    encode_texts,
    load_model,
    merge_lora,
    save_model,
)


def _read_weight_names(path: Path) -> set[str]:
    """Return the weight names in a saved model's safetensors file."""
    with safe_open(path / "model.safetensors", framework="pt") as weights:
        return set(weights.keys())


def test_merged_model_gives_lora_vectors(
    tiny_settings: Settings, tmp_path: Path
) -> None:
    """LoRA trains only its own weights, and the merged, saved model gives the LoRA vectors."""
    settings = tiny_settings
    assert settings.lora is not None
    texts = [
        settings.model.query_prefix + "a sad song about the rain",
        settings.model.document_prefix + "rain falls on the empty street",
    ]
    max_length = settings.model.document_max_length
    batch_size = settings.encode_batch_size
    model = load_model(settings)
    base_vectors = encode_texts(model, texts, max_length, batch_size)

    add_lora(model, settings.lora.model_copy(update={"layers": 2}))
    trainable = [
        name for name, weight in model.named_parameters() if weight.requires_grad
    ]
    assert trainable
    assert all(
        "lora_" in name and re.search(r"\.layers\.[23]\.", name) for name in trainable
    )

    # peft starts lora_B at zero, which would leave the vectors unchanged.
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if "lora_B" in name:
                weight.normal_()
    lora_vectors = encode_texts(model, texts, max_length, batch_size)
    assert not np.allclose(lora_vectors, base_vectors, atol=1e-3)

    merge_lora(model)
    save_model(model, tmp_path / "merged")
    merged = load_model(settings, tmp_path / "merged")
    merged_vectors = encode_texts(merged, texts, max_length, batch_size)
    np.testing.assert_allclose(merged_vectors, lora_vectors, atol=1e-5)
    assert _read_weight_names(tmp_path / "merged") == _read_weight_names(
        Path(settings.model.base)
    )


def test_encode_texts_gives_fp32(tiny_settings: Settings) -> None:
    """An fp16 model's vectors come back as fp32, so search never runs in fp16."""
    model = load_model(tiny_settings, dtype="float16")
    max_length = tiny_settings.model.document_max_length
    vectors = encode_texts(model, ["a short text"], max_length, batch_size=1)
    assert vectors.dtype == np.float32
