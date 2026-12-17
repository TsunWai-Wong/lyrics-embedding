"""Score a model: search all songs for every request of a split."""

import argparse
import json
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

from lyrics_embedding.config import Settings, load_settings
from lyrics_embedding.data import Example, Song, load_examples, load_songs
from lyrics_embedding.model import encode_texts, load_model

type ScoredSplit = Literal["validation", "test"]
# Turns texts into unit-length vectors, reading at most the given number of tokens of each.
type Encode = Callable[[list[str], int], NDArray[np.float32]]


@dataclass(frozen=True)
class Metrics:
    """Search quality over a split's requests.

    `hit` maps k to the share of requests whose song is in the top k.
    `mrr` and `ndcg` use the whole ranking, with no cutoff.
    """

    hit: dict[int, float]
    mrr: float
    ndcg: float


def rank_songs(
    request_vectors: NDArray[np.float32],
    song_vectors: NDArray[np.float32],
    answers: NDArray[np.intp],
) -> NDArray[np.intp]:
    """Return where each request's song ranks among all songs, counted from 1.

    Args:
        request_vectors: One unit-length row per request.
        song_vectors: One unit-length row per song.
        answers: For each request, the row of its song in `song_vectors`.

    Returns:
        One rank per request. A request whose song scores NaN ranks last.
    """
    scores = request_vectors @ song_vectors.T
    answer_scores = scores[np.arange(len(answers)), answers]
    ranks = 1 + (scores > answer_scores[:, None]).sum(axis=1)
    # No score is greater than NaN, so without this a NaN vector would rank first.
    return np.where(np.isnan(answer_scores), len(song_vectors), ranks)


def compute_metrics(ranks: NDArray[np.intp], max_k: int) -> Metrics:
    """Compute hit@k for k = 1 to `max_k`, MRR and nDCG.

    Each request has one right song, so nDCG is the mean of 1 / log2(rank + 1).

    Args:
        ranks: Where each request's song ranks, counted from 1.
        max_k: The largest k for hit@k.

    Returns:
        The metrics.
    """
    return Metrics(
        hit={k: float(np.mean(ranks <= k)) for k in range(1, max_k + 1)},
        mrr=float(np.mean(1 / ranks)),
        ndcg=float(np.mean(1 / np.log2(ranks + 1))),
    )


def encode_songs(
    encode: Encode, songs: list[Song], max_length: int
) -> NDArray[np.float32]:
    """Encode each song as the sum of its text vectors, normalized.

    Args:
        encode: Turns texts into unit-length vectors.
        songs: Songs that all have the same number of texts.
        max_length: The most tokens read from each text.

    Returns:
        One unit-length row per song.
    """
    texts = [text for song in songs for text in song.texts]
    vectors = encode(texts, max_length)
    summed = vectors.reshape(len(songs), -1, vectors.shape[1]).sum(axis=1)
    return summed / np.linalg.norm(summed, axis=1, keepdims=True)


def find_answers(songs: list[Song], examples: list[Example]) -> NDArray[np.intp]:
    """Return the row of each example's song in `songs`.

    Args:
        songs: Every song, in the order of the song vectors.
        examples: The requests, each with the song it asks for.

    Returns:
        One row per example.
    """
    rows = {song.song_id: row for row, song in enumerate(songs)}
    return np.array([rows[example.song_id] for example in examples])


@dataclass(frozen=True)
class SplitVectors:
    """Every song's vector, a split's request vectors, and each request's song row."""

    songs: NDArray[np.float32]
    requests: NDArray[np.float32]
    answers: NDArray[np.intp]


def encode_split(
    encode: Encode, settings: Settings, split: ScoredSplit
) -> SplitVectors:
    """Encode all songs, corpus included, and every request of a split.

    Args:
        encode: Turns texts into unit-length vectors.
        settings: The run's settings.
        split: The split whose requests are encoded.

    Returns:
        The vectors, ready for `rank_songs`.
    """
    songs = list(load_songs(settings).values())
    examples = load_examples(settings, split)
    return SplitVectors(
        songs=encode_songs(encode, songs, settings.model.document_max_length),
        requests=encode(
            [example.request for example in examples], settings.model.query_max_length
        ),
        answers=find_answers(songs, examples),
    )


def score_model(
    model: SentenceTransformer, settings: Settings, split: ScoredSplit
) -> Metrics:
    """Search all songs, corpus included, for every request of a split.

    Args:
        model: The embedding model.
        settings: The run's settings.
        split: The split whose requests are scored.

    Returns:
        The split's metrics.
    """
    encode = partial(encode_texts, model, batch_size=settings.encode_batch_size)
    vectors = encode_split(encode, settings, split)
    ranks = rank_songs(vectors.requests, vectors.songs, vectors.answers)
    return compute_metrics(ranks, settings.eval.max_k)


def read_commit() -> str:
    """Return the current git commit, ending in `-dirty` if tracked files changed."""
    command = ["git", "describe", "--always", "--dirty", "--abbrev=40"]
    return subprocess.run(
        command, capture_output=True, text=True, check=True
    ).stdout.strip()


def main() -> None:
    """Score a run's model on a split and write its metrics file.

    A run with `lora` scores its merged model, and any other run the base model.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    settings = load_settings(args.config)
    commit = read_commit()
    merged = settings.output_dir / settings.name / "merged" if settings.lora else None
    metrics = score_model(load_model(settings, merged), settings, args.split)
    path = _save_metrics(settings, args.config, commit, args.split, metrics)
    print(f"MRR {metrics.mrr:.3f}, nDCG {metrics.ndcg:.3f}. Wrote {path}")


def _save_metrics(
    settings: Settings,
    config_path: Path,
    commit: str,
    split: ScoredSplit,
    metrics: Metrics,
) -> Path:
    """Write the run's config, git commit, split and metrics to a JSON file.

    `commit` is read when the run starts, so a commit made during the run
    isn't recorded.

    The validation result goes to `metrics.json` and the test result to
    `metrics_test.json`, so scoring the test split never overwrites it.
    """
    name = "metrics.json" if split == "validation" else f"metrics_{split}.json"
    path = settings.results_dir / settings.name / name
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "config": yaml.safe_load(config_path.read_text()),
        "commit": commit,
        "split": split,
        "metrics": asdict(metrics),
    }
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    return path


if __name__ == "__main__":
    main()
