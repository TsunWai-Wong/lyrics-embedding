"""Score the vLLM server on the validation split, then time its requests at rising concurrency."""

import argparse
import asyncio
import json
import time
from dataclasses import asdict, dataclass
from functools import partial
from itertools import cycle, islice
from pathlib import Path

import httpx
import numpy as np
import yaml

from lyrics_embedding.benchmark import Latency, compute_latency
from lyrics_embedding.config import ServeSettings, Settings, load_settings
from lyrics_embedding.data import load_examples
from lyrics_embedding.evaluate import (
    Encode,
    Metrics,
    compute_metrics,
    encode_split,
    rank_songs,
    read_commit,
)
from serving.client import build_request, encode_served


@dataclass(frozen=True)
class LevelResult:
    """Request latency and throughput at one concurrency level."""

    request_ms: Latency
    requests_per_second: float


@dataclass(frozen=True)
class LoadTest:
    """The served model's validation quality, and its speed at each concurrency level.

    `nan_vectors` counts the song and request vectors that hold a NaN.
    """

    nan_vectors: int
    metrics: Metrics
    levels: dict[int, LevelResult]


def score_served(settings: Settings, served: Encode) -> tuple[Metrics, int]:
    """Score the server on the validation split, as `evaluate.py` scores a model.

    Args:
        settings: The run's settings.
        served: Encodes texts with the server.

    Returns:
        The metrics, and how many song and request vectors hold a NaN.
    """
    vectors = encode_split(served, settings, "validation")
    ranks = rank_songs(vectors.requests, vectors.songs, vectors.answers)
    all_vectors = np.concatenate([vectors.songs, vectors.requests])
    nan_vectors = int(np.isnan(all_vectors).any(axis=1).sum())
    return compute_metrics(ranks, settings.eval.max_k), nan_vectors


async def measure_level(
    client: httpx.AsyncClient,
    model: str,
    texts: list[str],
    max_length: int,
    concurrency: int,
) -> LevelResult:
    """Send each text as its own request, with at most `concurrency` in flight.

    Args:
        client: A client whose base URL is the server's.
        model: The served model's name.
        texts: Requests that already have their prefix, one per POST.
        max_length: The most tokens read from each text; the end is cut.
        concurrency: How many requests may wait for an answer at once.

    Returns:
        The latency of each request, and the requests answered per second.
    """
    semaphore = asyncio.Semaphore(concurrency)
    seconds: list[float] = []

    async def send(text: str) -> None:
        """Send one text once a slot is free, and time only the request."""
        async with semaphore:
            start = time.perf_counter()
            response = await client.post(
                "/v1/embeddings", json=build_request(model, [text], max_length)
            )
            response.raise_for_status()
            seconds.append(time.perf_counter() - start)

    start = time.perf_counter()
    await asyncio.gather(*(send(text) for text in texts))
    elapsed = time.perf_counter() - start
    return LevelResult(compute_latency(seconds), len(texts) / elapsed)


async def measure_levels(
    client: httpx.AsyncClient, settings: Settings, serve: ServeSettings
) -> dict[int, LevelResult]:
    """Run `measure_level` at each of `serve.concurrency_levels`, one after another.

    Each level sends `serve.requests_per_level` validation requests, repeated
    from the first if there are too few.

    Args:
        client: A client whose base URL is the server's.
        settings: The run's settings.
        serve: The run's `serve` settings.

    Returns:
        The result at each level.
    """
    requests = [example.request for example in load_examples(settings, "validation")]
    texts = list(islice(cycle(requests), serve.requests_per_level))
    max_length = settings.model.query_max_length
    return {
        level: await measure_level(client, settings.name, texts, max_length, level)
        for level in serve.concurrency_levels
    }


def main() -> None:
    """Load-test the server and write `RESULTS_DIR/<name>/serving.json`.

    Scoring runs first, so it also warms the server up.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    settings = load_settings(args.config)
    if settings.serve is None:
        raise SystemExit(f"{settings.name} has no serve settings.")
    if settings.server_url is None:
        raise SystemExit("SERVER_URL is not set in .env.")
    commit = read_commit()
    with httpx.Client(
        base_url=settings.server_url, timeout=settings.serve.timeout
    ) as client:
        served = partial(
            encode_served,
            client,
            settings.name,
            batch_size=settings.encode_batch_size,
        )
        metrics, nan_vectors = score_served(settings, served)
    print(f"MRR {metrics.mrr:.3f}, {nan_vectors} NaN vectors")
    levels = asyncio.run(_load_server(settings, settings.serve, settings.server_url))
    for level, result in levels.items():
        print(
            f"{level} at once: p50 {result.request_ms.p50:.1f} ms, "
            f"p95 {result.request_ms.p95:.1f} ms, "
            f"{result.requests_per_second:.1f} requests/s"
        )
    path = _save_load_test(
        settings, args.config, commit, LoadTest(nan_vectors, metrics, levels)
    )
    print(f"Wrote {path}")


async def _load_server(
    settings: Settings, serve: ServeSettings, server_url: str
) -> dict[int, LevelResult]:
    """Open a client with a connection for each request in flight, and run every level."""
    limits = httpx.Limits(max_connections=max(serve.concurrency_levels))
    async with httpx.AsyncClient(
        base_url=server_url, timeout=serve.timeout, limits=limits
    ) as client:
        return await measure_levels(client, settings, serve)


def _save_load_test(
    settings: Settings, config_path: Path, commit: str, load_test: LoadTest
) -> Path:
    """Write the run's config, git commit, split and results to `serving.json`."""
    path = settings.results_dir / settings.name / "serving.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "config": yaml.safe_load(config_path.read_text()),
        "commit": commit,
        "split": "validation",
        **asdict(load_test),
    }
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    return path


if __name__ == "__main__":
    main()
