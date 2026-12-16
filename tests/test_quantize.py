"""Test the model variants on a tiny random copy of the smoke model."""

from pathlib import Path

import numpy as np
from transformers import AutoConfig

from lyrics_embedding.config import Dtype, Settings
from lyrics_embedding.model import (
    encode_onnx,
    encode_texts,
    load_model,
    load_onnx,
    save_model,
)
from lyrics_embedding.quantize import export_onnx, quantize_model


def _make_texts(settings: Settings) -> list[str]:
    """Return a request and a song text, with their prefixes."""
    return [
        settings.model.query_prefix + "a sad song about the rain",
        settings.model.document_prefix + "rain falls on the empty street",
    ]


def test_onnx_matches_pytorch(tiny_settings: Settings, tmp_path: Path) -> None:
    """The exported model gives the PyTorch vectors, also past the sliding window."""
    settings = tiny_settings
    model = load_model(settings).cpu()
    window = AutoConfig.from_pretrained(settings.model.base).text_config.sliding_window
    long_text = settings.model.document_prefix + "rain " * window
    texts = [*_make_texts(settings), long_text]
    max_length = 2 * window
    batch_size = settings.encode_batch_size

    export_onnx(model, tmp_path / "model.onnx")
    model.tokenizer.save_pretrained(tmp_path)
    onnx_vectors = encode_onnx(load_onnx(tmp_path), texts, max_length, batch_size)
    torch_vectors = encode_texts(model, texts, max_length, batch_size)
    np.testing.assert_allclose(onnx_vectors, torch_vectors, atol=1e-5)


def test_variants_give_vectors(tiny_settings: Settings) -> None:
    """Each variant loads and gives one vector of the model's size per text."""
    settings = tiny_settings
    texts = _make_texts(settings)
    max_length = settings.model.document_max_length
    batch_size = settings.encode_batch_size
    model = load_model(settings)
    expected_shape = encode_texts(model, texts, max_length, batch_size).shape
    merged = settings.output_dir / settings.name / "merged"
    save_model(model, merged)
    dtypes: dict[str, Dtype] = {"fp32": "float32", "fp16": "float16"}

    for variant in settings.quantize.model_variants:
        path = quantize_model(settings, merged, variant)
        if variant == "int8":
            vectors = encode_onnx(load_onnx(path), texts, max_length, batch_size)
        else:
            variant_model = load_model(settings, path, dtypes[variant])
            vectors = encode_texts(variant_model, texts, max_length, batch_size)
        assert vectors.shape == expected_shape, variant
