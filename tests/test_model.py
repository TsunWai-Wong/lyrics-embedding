"""Test adding, merging and saving LoRA on a tiny random copy of the smoke model."""

import re
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModel

from lyrics_embedding.config import Settings, load_settings
from lyrics_embedding.model import (
    add_lora,
    encode_texts,
    load_model,
    merge_lora,
    save_model,
)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Load smoke.yaml with `model.base` set to a tiny random copy of its model."""
    repo = Path(__file__).parents[1]
    env_path = tmp_path / ".env"
    env_path.write_text(
        "DATA_DIR=data\nOUTPUT_DIR=outputs\nRESULTS_DIR=results\nENCODE_BATCH_SIZE=2\n"
    )
    settings = load_settings(repo / "configs" / "smoke.yaml", env_path)
    return _with_base(
        settings, _build_tiny_model(settings.model.base, tmp_path / "tiny")
    )


def _build_tiny_model(base: str, path: Path) -> Path:
    """Save a small random model with the same parts, files and weight names as `base`."""
    snapshot = snapshot_download(base, ignore_patterns=["*.safetensors"])
    shutil.copytree(snapshot, path, ignore=shutil.ignore_patterns("*.safetensors"))
    config = AutoConfig.from_pretrained(path)
    config.text_config.update(
        {
            "num_hidden_layers": 4,
            "layer_types": ["sliding_attention", "full_attention"] * 2,
            "per_layer_config": {},
            "hidden_size": 64,
            "intermediate_size": 128,
            "hidden_size_per_layer_input": 16,
            "head_dim": 16,
            "embedding_dim": 32,
        }
    )
    config.audio_config.update(
        {
            "num_hidden_layers": 1,
            "hidden_size": 64,
            "num_attention_heads": 2,
            "output_proj_dims": 64,
        }
    )
    config.vision_config.update(
        {
            "num_hidden_layers": 1,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
        }
    )
    torch.manual_seed(0)
    AutoModel.from_config(config).save_pretrained(path)
    return path


def _with_base(settings: Settings, path: Path) -> Settings:
    """Return a copy of the settings that loads the model saved at `path`."""
    model = settings.model.model_copy(update={"base": str(path)})
    return settings.model_copy(update={"model": model})


def _read_weight_names(path: Path) -> set[str]:
    """Return the weight names in a saved model's safetensors file."""
    with safe_open(path / "model.safetensors", framework="pt") as weights:
        return set(weights.keys())


def test_merged_model_gives_lora_vectors(settings: Settings, tmp_path: Path) -> None:
    """LoRA trains only its own weights, and the merged, saved model gives the LoRA vectors."""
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
    merged = load_model(_with_base(settings, tmp_path / "merged"))
    merged_vectors = encode_texts(merged, texts, max_length, batch_size)
    np.testing.assert_allclose(merged_vectors, lora_vectors, atol=1e-5)
    assert _read_weight_names(tmp_path / "merged") == _read_weight_names(
        Path(settings.model.base)
    )
