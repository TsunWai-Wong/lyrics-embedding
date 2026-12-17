"""Test the ONNX export on a tiny random copy of the smoke model.

`test_benchmark.py` loads and encodes every variant that `quantize_model` writes.
"""

from pathlib import Path

import numpy as np
from transformers import AutoConfig

from lyrics_embedding.config import Settings
from lyrics_embedding.model import encode_onnx, encode_texts, load_model, load_onnx
from lyrics_embedding.quantize import export_onnx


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
