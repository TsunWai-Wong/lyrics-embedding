"""Tests for loading run settings."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from lyrics_embedding.config import load_results_dir, load_settings


@pytest.fixture
def configs_dir() -> Path:
    """Return the repo's `configs/` folder."""
    return Path(__file__).parents[1] / "configs"


@pytest.fixture
def env_path(tmp_path: Path) -> Path:
    """Write a `.env` file for the tests and return its path."""
    path = tmp_path / ".env"
    path.write_text(
        "DATA_DIR=data\nOUTPUT_DIR=outputs\nRESULTS_DIR=results\nENCODE_BATCH_SIZE=2\nHF_TOKEN=\n"
    )
    return path


def _write_smoke_with(
    configs_dir: Path, tmp_path: Path, section: str | None, key: str, value: object
) -> Path:
    """Write a copy of smoke.yaml with one key set, and return its path."""
    run = yaml.safe_load((configs_dir / "smoke.yaml").read_text())
    (run[section] if section else run)[key] = value
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(run))
    return path


def test_load_smoke(configs_dir: Path, env_path: Path) -> None:
    """smoke.yaml loads and caps the examples."""
    settings = load_settings(configs_dir / "smoke.yaml", env_path)
    assert settings.name == "smoke"
    assert settings.data.max_examples == 4
    assert settings.data_dir == Path("data")
    assert settings.hf_token is None


def test_load_baseline(configs_dir: Path, env_path: Path) -> None:
    """0_baseline_lyric.yaml loads the base model with no training."""
    settings = load_settings(configs_dir / "0_baseline_lyric.yaml", env_path)
    assert settings.model.base == "google/embeddinggemma-2"
    assert settings.lora is None
    assert settings.train is None
    assert settings.pairs is None
    assert settings.quantize is None


def test_load_every_config(configs_dir: Path, env_path: Path) -> None:
    """Every config in `configs/` loads, and its name matches its file."""
    for path in configs_dir.glob("*.yaml"):
        assert load_settings(path, env_path).name == path.stem


@pytest.mark.parametrize("section", [None, "train"])
def test_rejects_unknown_key(
    configs_dir: Path, tmp_path: Path, env_path: Path, section: str | None
) -> None:
    """An unknown key fails, at the top level or inside a section."""
    path = _write_smoke_with(configs_dir, tmp_path, section, "lerning_rate", 0.1)
    with pytest.raises(ValidationError, match="lerning_rate"):
        load_settings(path, env_path)


def test_load_results_dir(env_path: Path) -> None:
    """RESULTS_DIR loads from `.env` alone, with no run config."""
    assert load_results_dir(env_path) == Path("results")


def test_rejects_missing_results_dir(tmp_path: Path) -> None:
    """A `.env` without RESULTS_DIR fails."""
    path = tmp_path / ".env"
    path.write_text("DATA_DIR=data\n")
    with pytest.raises(ValueError, match="RESULTS_DIR"):
        load_results_dir(path)


def test_rejects_wrong_type(configs_dir: Path, tmp_path: Path, env_path: Path) -> None:
    """A value of the wrong type fails instead of being converted."""
    path = _write_smoke_with(configs_dir, tmp_path, "lora", "r", "16")
    with pytest.raises(ValidationError, match="lora.r"):
        load_settings(path, env_path)
