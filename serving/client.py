"""Check that the vLLM server's vectors match the ones `evaluate.py` makes for the same texts."""

import argparse
from functools import partial
from pathlib import Path

import httpx
import numpy as np
from numpy.typing import NDArray

from lyrics_embedding.benchmark import VectorCheck, compare_vectors
from lyrics_embedding.config import ServeSettings, Settings, load_settings
from lyrics_embedding.data import load_examples, load_songs
from lyrics_embedding.evaluate import Encode, encode_songs
from lyrics_embedding.model import encode_texts, load_model


def build_request(model: str, texts: list[str], max_length: int) -> dict[str, object]:
    """Build a `/v1/embeddings` body that cuts texts as `encode_texts` does.

    Args:
        model: The served model's name.
        texts: Texts that already have their prefix.
        max_length: The most tokens read from each text; the end is cut.

    Returns:
        The JSON body.
    """
    return {
        "model": model,
        "input": texts,
        "truncate_prompt_tokens": max_length,
        "truncation_side": "right",
    }


def encode_served(
    client: httpx.Client,
    model: str,
    texts: list[str],
    max_length: int,
    batch_size: int,
) -> NDArray[np.float32]:
    """Encode texts with the server's `/v1/embeddings` endpoint, as `encode_texts` does.

    Args:
        client: A client whose base URL is the server's.
        model: The served model's name.
        texts: Texts that already have their prefix.
        max_length: The most tokens read from each text; the end is cut.
        batch_size: How many texts each request sends.

    Returns:
        One row per text, in the order of `texts`.
    """
    rows = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = client.post(
            "/v1/embeddings", json=build_request(model, batch, max_length)
        )
        response.raise_for_status()
        rows += [row["embedding"] for row in response.json()["data"]]
    return np.array(rows, dtype=np.float32)


def check_server(
    settings: Settings, serve: ServeSettings, served: Encode, reference: Encode
) -> VectorCheck:
    """Compare served and reference vectors for the first validation requests and their songs.

    Songs are encoded as `evaluate.py` does, so with `data.document_text: both`
    each song's vector is the sum of its lyric and summary vectors.

    Args:
        settings: The run's settings.
        serve: The run's `serve` settings.
        served: Encodes texts with the server.
        reference: Encodes texts with the run's model, as `evaluate.py` does.

    Returns:
        The NaN count and the cosine similarities.

    Raises:
        ValueError: If a served vector has a NaN, or a cosine is below `serve.min_cosine`.
    """
    examples = load_examples(settings, "validation")[: serve.num_examples]
    all_songs = load_songs(settings)
    songs = [all_songs[example.song_id] for example in examples]
    requests = [example.request for example in examples]

    def encode_all(encode: Encode) -> NDArray[np.float32]:
        """Encode the songs, then the requests."""
        return np.concatenate(
            [
                encode_songs(encode, songs, settings.model.document_max_length),
                encode(requests, settings.model.query_max_length),
            ]
        )

    check = compare_vectors(encode_all(served), encode_all(reference))
    if (
        check.nan_vectors
        or check.cosine_min is None
        or check.cosine_min < serve.min_cosine
    ):
        raise ValueError(f"The served vectors don't match: {check}")
    return check


def main() -> None:
    """Check the server's vectors against the run's merged model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    settings = load_settings(args.config)
    if settings.serve is None:
        raise SystemExit(f"{settings.name} has no serve settings.")
    if settings.server_url is None:
        raise SystemExit("SERVER_URL is not set in .env.")
    model = load_model(settings, settings.output_dir / settings.name / "merged")
    reference = partial(encode_texts, model, batch_size=settings.encode_batch_size)
    with httpx.Client(
        base_url=settings.server_url, timeout=settings.serve.timeout
    ) as client:
        served = partial(
            encode_served,
            client,
            settings.name,
            batch_size=settings.encode_batch_size,
        )
        check = check_server(settings, settings.serve, served, reference)
    print(f"The served vectors match: {check}")


if __name__ == "__main__":
    main()
