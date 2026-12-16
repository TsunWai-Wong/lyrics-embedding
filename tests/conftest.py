"""Shared fixtures: smoke.yaml with a tiny random copy of its model."""

import shutil
from pathlib import Path

import pytest
import torch
import yaml
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModel

from lyrics_embedding.config import Settings, load_settings


@pytest.fixture(scope="session")
def repo() -> Path:
    """Return the repo's root folder."""
    return Path(__file__).parents[1]


@pytest.fixture(scope="session")
def tiny_model(repo: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Save a small random model with the same parts, files and weight names as smoke's."""
    smoke = yaml.safe_load((repo / "configs" / "smoke.yaml").read_text())
    path = tmp_path_factory.mktemp("tiny")
    snapshot = snapshot_download(
        smoke["model"]["base"], ignore_patterns=["*.safetensors"]
    )
    shutil.copytree(
        snapshot,
        path,
        ignore=shutil.ignore_patterns("*.safetensors"),
        dirs_exist_ok=True,
    )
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


@pytest.fixture
def tiny_settings(repo: Path, tmp_path: Path, tiny_model: Path) -> Settings:
    """Load smoke.yaml with the tiny model in fp32, the repo's data and outputs in `tmp_path`.

    fp32 lets the tests compare vectors closely.
    """
    env_path = tmp_path / ".env"
    env_path.write_text(
        f"DATA_DIR={repo / 'data'}\nOUTPUT_DIR={tmp_path / 'outputs'}\n"
        f"RESULTS_DIR={tmp_path / 'results'}\nENCODE_BATCH_SIZE=2\n"
    )
    settings = load_settings(repo / "configs" / "smoke.yaml", env_path)
    model = settings.model.model_copy(
        update={"base": str(tiny_model), "dtype": "float32"}
    )
    return settings.model_copy(update={"model": model})
