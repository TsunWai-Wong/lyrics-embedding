"""Test the benchmark's vector checks and formats, and a whole run on a tiny model."""

import sys
from functools import partial
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from lyrics_embedding import benchmark, quantize
from lyrics_embedding.benchmark import (
    VectorCheck,
    compare_vectors,
    run_benchmark,
    store_vectors,
)
from lyrics_embedding.config import Settings, VectorFormat, load_settings
from lyrics_embedding.evaluate import rank_songs, score_model
from lyrics_embedding.model import load_model, save_model
from lyrics_embedding.quantize import quantize_model


@pytest.fixture
def small_settings(tiny_settings: Settings, tmp_path: Path) -> Settings:
    """Keep every 50th song of the data, so a whole benchmark runs in seconds."""
    lines = (tiny_settings.data_dir / "combined.jsonl").read_text().splitlines()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "combined.jsonl").write_text("\n".join(lines[::50]) + "\n")
    return tiny_settings.model_copy(update={"data_dir": data_dir})


def test_compare_vectors() -> None:
    """Vectors with a NaN are counted and left out of the cosines."""
    reference = np.eye(3, dtype=np.float32)
    vectors = np.array([[1, 0, 0], [0, 0.6, 0.8], [np.nan, 0, 0]], dtype=np.float32)
    check = compare_vectors(vectors, reference)
    assert check.nan_vectors == 1
    assert check.cosine_mean == pytest.approx(0.8)
    assert check.cosine_min == pytest.approx(0.6)


def test_compare_vectors_all_nan() -> None:
    """With a NaN in every vector, there are no cosines."""
    vectors = np.full((2, 3), np.nan, dtype=np.float32)
    check = compare_vectors(vectors, np.eye(2, 3, dtype=np.float32))
    assert check == VectorCheck(nan_vectors=2, cosine_mean=None, cosine_min=None)


@pytest.mark.parametrize(
    ("vector_format", "bytes_per_song"), [("fp32", 64), ("int8", 16), ("binary", 2)]
)
def test_store_vectors(vector_format: VectorFormat, bytes_per_song: int) -> None:
    """Each format has its index size, and each song still ranks first for itself."""
    vectors = np.random.default_rng(0).standard_normal((5, 16)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    stored, index_bytes = store_vectors(vectors, vector_format)
    assert index_bytes == 5 * bytes_per_song
    assert rank_songs(vectors, stored, np.arange(5)).tolist() == [1] * 5


def test_run_benchmark(small_settings: Settings) -> None:
    """Every variant and format is benchmarked, and fp32 scores as `evaluate.py` does."""
    settings = small_settings
    assert settings.quantize is not None
    variants = settings.quantize.model_variants
    merged = settings.output_dir / settings.name / "merged"
    save_model(load_model(settings), merged)
    for variant in variants:
        quantize_model(settings, merged, variant)

    result = run_benchmark(settings, settings.quantize)

    assert list(result.model_variants) == variants
    assert list(result.compared_with_fp32) == variants
    assert list(result.vector_formats) == settings.quantize.vector_formats
    fp32 = result.model_variants["fp32"]
    expected = score_model(load_model(settings, merged), settings, "validation")
    assert fp32.metrics == expected
    assert result.vector_formats["fp32"].metrics == expected
    check = result.compared_with_fp32["fp32"]
    assert check.nan_vectors == 0
    assert check.cosine_min == pytest.approx(1)


@pytest.mark.parametrize("module", [quantize, benchmark])
def test_main_skips_without_quantize(
    module: ModuleType, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run with `quantize: null`, such as 0_baseline_lyric, is neither quantized nor benchmarked."""
    env_path = tmp_path / ".env"
    env_path.write_text(
        f"DATA_DIR={repo / 'data'}\nOUTPUT_DIR={tmp_path / 'outputs'}\n"
        f"RESULTS_DIR={tmp_path / 'results'}\nENCODE_BATCH_SIZE=2\n"
    )
    config = repo / "configs" / "0_baseline_lyric.yaml"
    monkeypatch.setattr(
        module, "load_settings", partial(load_settings, env_path=env_path)
    )
    monkeypatch.setattr(sys, "argv", [module.__name__, "--config", str(config)])
    module.main()
    assert not (tmp_path / "outputs").exists()
    assert not (tmp_path / "results").exists()
