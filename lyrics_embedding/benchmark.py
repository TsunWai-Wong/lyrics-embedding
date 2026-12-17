"""Measure each model variant's speed, memory, size and quality, and each song vector format's size and quality."""

import argparse
import gc
import json
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml
from numpy.typing import NDArray

from lyrics_embedding.config import (
    QuantizeSettings,
    Settings,
    Variant,
    VectorFormat,
    load_settings,
)
from lyrics_embedding.data import Example, Song, load_examples, load_songs
from lyrics_embedding.evaluate import (
    Encode,
    Metrics,
    compute_metrics,
    encode_songs,
    find_answers,
    rank_songs,
    read_commit,
)
from lyrics_embedding.model import encode_onnx, encode_texts, load_model, load_onnx
from lyrics_embedding.quantize import measure_size


@dataclass(frozen=True)
class Latency:
    """The time to encode one request on its own, in milliseconds."""

    p50: float
    p95: float


@dataclass(frozen=True)
class VariantResult:
    """A model variant's speed, memory, size and quality.

    `memory_mb` is the peak CUDA memory on a GPU and the growth of the
    process's RSS on the CPU. It is None on MPS, which has no peak to read.
    """

    device: str
    size_mb: float
    memory_mb: float | None
    songs_per_second: float
    request_ms: Latency
    metrics: Metrics


@dataclass(frozen=True)
class VectorCheck:
    """How a variant's vectors compare with the fp32 vectors.

    The cosines leave out vectors with a NaN, and are None if every vector has one.
    """

    nan_vectors: int
    cosine_mean: float | None
    cosine_min: float | None


@dataclass(frozen=True)
class FormatResult:
    """A song vector format's index size and search quality."""

    index_bytes: int
    metrics: Metrics


@dataclass(frozen=True)
class Benchmark:
    """Every model variant and song vector format of a run, on the validation split."""

    model_variants: dict[Variant, VariantResult]
    compared_with_fp32: dict[Variant, VectorCheck]
    vector_formats: dict[VectorFormat, FormatResult]


@dataclass(frozen=True)
class _Vectors:
    """A variant's unit-length vectors for every song and every request."""

    songs: NDArray[np.float32]
    requests: NDArray[np.float32]


def run_benchmark(settings: Settings, quantize: QuantizeSettings) -> Benchmark:
    """Benchmark a run's model variants and song vector formats on the validation split.

    The variants must already be in `OUTPUT_DIR/<name>/`, written by `quantize.py`.

    Args:
        settings: The run's settings.
        quantize: The run's `quantize` settings. `model_variants` must include
            fp32, the reference.

    Returns:
        The results.
    """
    songs = list(load_songs(settings).values())
    examples = load_examples(settings, "validation")
    results: dict[Variant, VariantResult] = {}
    vectors: dict[Variant, _Vectors] = {}
    for variant in quantize.model_variants:
        results[variant], vectors[variant] = _benchmark_variant(
            settings, variant, songs, examples
        )
    reference = vectors["fp32"]
    answers = find_answers(songs, examples)
    formats: dict[VectorFormat, FormatResult] = {}
    for vector_format in quantize.vector_formats:
        stored, index_bytes = store_vectors(reference.songs, vector_format)
        ranks = rank_songs(reference.requests, stored, answers)
        metrics = compute_metrics(ranks, settings.eval.max_k)
        formats[vector_format] = FormatResult(index_bytes, metrics)
    return Benchmark(
        model_variants=results,
        compared_with_fp32={
            variant: compare_vectors(
                np.concatenate([found.songs, found.requests]),
                np.concatenate([reference.songs, reference.requests]),
            )
            for variant, found in vectors.items()
        },
        vector_formats=formats,
    )


def compare_vectors(
    vectors: NDArray[np.float32], reference: NDArray[np.float32]
) -> VectorCheck:
    """Count the vectors with a NaN, and compare the rest with the reference.

    Args:
        vectors: One unit-length row per text.
        reference: The fp32 vectors of the same texts.

    Returns:
        The NaN count and the cosine similarities.
    """
    has_nan = np.isnan(vectors).any(axis=1)
    cosines = (vectors[~has_nan] * reference[~has_nan]).sum(axis=1)
    return VectorCheck(
        nan_vectors=int(has_nan.sum()),
        cosine_mean=float(cosines.mean()) if cosines.size else None,
        cosine_min=float(cosines.min()) if cosines.size else None,
    )


def store_vectors(
    vectors: NDArray[np.float32], vector_format: VectorFormat
) -> tuple[NDArray[np.float32], int]:
    """Store song vectors in a format, as a search index would.

    int8 uses one scale for every number, so dot products keep their order.
    binary keeps each number's sign, which is scored as +1 or -1.

    Args:
        vectors: One unit-length fp32 row per song.
        vector_format: The format to store them in.

    Returns:
        The stored vectors as fp32, ready to score, and the index size in bytes.
    """
    match vector_format:
        case "fp32":
            return vectors, vectors.nbytes
        case "int8":
            scale = np.abs(vectors).max() / np.iinfo(np.int8).max
            stored = np.round(vectors / scale).astype(np.int8)
            return stored.astype(np.float32), stored.nbytes
        case "binary":
            signs = vectors > 0
            index_bytes = np.packbits(signs, axis=1).nbytes
            return np.where(signs, 1, -1).astype(np.float32), index_bytes


def compute_latency(seconds: list[float]) -> Latency:
    """Return the p50 and p95 of request times, in milliseconds.

    Args:
        seconds: How long each request took, in seconds.

    Returns:
        The latency.
    """
    p50, p95 = np.percentile(seconds, [50, 95]) * 1000
    return Latency(p50=float(p50), p95=float(p95))


def main() -> None:
    """Benchmark a run and write `RESULTS_DIR/<name>/benchmark.json`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    settings = load_settings(args.config)
    if settings.quantize is None:
        print(f"{settings.name} has no quantize settings, so it is not benchmarked.")
        return
    commit = read_commit()
    benchmark = run_benchmark(settings, settings.quantize)
    for variant, result in benchmark.model_variants.items():
        print(
            f"{variant}: MRR {result.metrics.mrr:.3f}, "
            f"p50 {result.request_ms.p50:.1f} ms on {result.device}"
        )
    path = _save_benchmark(settings, args.config, commit, benchmark)
    print(f"Wrote {path}")


def _benchmark_variant(
    settings: Settings, variant: Variant, songs: list[Song], examples: list[Example]
) -> tuple[VariantResult, _Vectors]:
    """Load one variant, encode every song and request, and time and score it."""
    path = settings.output_dir / settings.name / variant
    _free_memory()
    rss_before = psutil.Process().memory_info().rss
    encode, device = _load_variant(settings, variant, path)

    start = time.perf_counter()
    song_vectors = encode_songs(encode, songs, settings.model.document_max_length)
    songs_per_second = len(songs) / (time.perf_counter() - start)
    requests = [example.request for example in examples]
    request_vectors = encode(requests, settings.model.query_max_length)
    request_ms = _measure_latency(encode, requests, settings.model.query_max_length)
    ranks = rank_songs(request_vectors, song_vectors, find_answers(songs, examples))

    result = VariantResult(
        device=device,
        size_mb=measure_size(path) / 1e6,
        memory_mb=_measure_memory(device, rss_before),
        songs_per_second=songs_per_second,
        request_ms=request_ms,
        metrics=compute_metrics(ranks, settings.eval.max_k),
    )
    return result, _Vectors(song_vectors, request_vectors)


def _load_variant(
    settings: Settings, variant: Variant, path: Path
) -> tuple[Encode, str]:
    """Load a variant on the hardware it is meant for, and return its encoder and device.

    fp32 and fp16 run in PyTorch on the GPU, and int8 in ONNX Runtime on the CPU.
    """
    batch_size = settings.encode_batch_size
    match variant:
        case "int8":
            return partial(encode_onnx, load_onnx(path), batch_size=batch_size), "cpu"
        case "fp32":
            model = load_model(settings, path, "float32")
        case "fp16":
            model = load_model(settings, path, "float16")
    return partial(encode_texts, model, batch_size=batch_size), str(model.device)


def _measure_latency(encode: Encode, requests: list[str], max_length: int) -> Latency:
    """Time encoding each request on its own, as a search query arrives."""
    seconds = []
    for request in requests:
        start = time.perf_counter()
        encode([request], max_length)
        seconds.append(time.perf_counter() - start)
    return compute_latency(seconds)


def _free_memory() -> None:
    """Free the last variant's memory and reset the CUDA peak."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _measure_memory(device: str, rss_before: int) -> float | None:
    """Return the memory a variant took on its device, in MB."""
    if device.startswith("cuda"):
        return torch.cuda.max_memory_allocated() / 1e6
    if device == "cpu":
        return (psutil.Process().memory_info().rss - rss_before) / 1e6
    return None


def _save_benchmark(
    settings: Settings, config_path: Path, commit: str, benchmark: Benchmark
) -> Path:
    """Write the run's config, git commit, split and results to `benchmark.json`."""
    path = settings.results_dir / settings.name / "benchmark.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "config": yaml.safe_load(config_path.read_text()),
        "commit": commit,
        "split": "validation",
        **asdict(benchmark),
    }
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    return path


if __name__ == "__main__":
    main()
