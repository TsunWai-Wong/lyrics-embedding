"""Read the songs, requests and scored pairs, ready to encode."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from lyrics_embedding.config import Settings

type Split = Literal["training", "validation", "test", "corpus"]


class _Request(BaseModel):
    """A playlist request, stored in parts."""

    theme: str
    mood: list[str]
    scenario: str


class _Variant(BaseModel):
    """A rewritten training request."""

    text: str


class _SongRow(BaseModel):
    """One line of `combined.jsonl`."""

    song_id: int
    split: Split
    lyric: str
    summary: str
    request: _Request | None
    variants: list[_Variant]


class _PairRow(BaseModel):
    """One line of `pairs.jsonl`."""

    split: Split
    anchor: int
    candidate: int
    semantic: float
    emotional: float
    thematic: float


@dataclass(frozen=True)
class Song:
    """A song's texts, each with the document prefix.

    With `data.document_text: both` there are two, the lyric and the summary,
    and the song's vector is the sum of their vectors, normalized.
    """

    song_id: int
    split: Split
    texts: list[str]


@dataclass(frozen=True)
class Example:
    """A request that already has the query prefix, and the song it asks for."""

    request: str
    song_id: int


@dataclass(frozen=True)
class Candidate:
    """A song compared with an anchor, and its three hand-made scores."""

    song_id: int
    semantic: float
    emotional: float
    thematic: float


@dataclass(frozen=True)
class PairGroup:
    """An anchor song and its scored candidates."""

    anchor: int
    candidates: list[Candidate]


def load_songs(settings: Settings) -> dict[int, Song]:
    """Return every song by id, with the texts `data.document_text` picks.

    Args:
        settings: The run's settings.

    Returns:
        All songs of every split, corpus included.
    """
    songs = {}
    for row in _read_jsonl(settings.data_dir / "combined.jsonl", _SongRow):
        texts = {
            "lyric": [row.lyric],
            "summary": [row.summary],
            "both": [row.lyric, row.summary],
        }[settings.data.document_text]
        songs[row.song_id] = Song(
            row.song_id,
            row.split,
            [settings.model.document_prefix + text for text in texts],
        )
    return songs


def load_examples(settings: Settings, split: Split) -> list[Example]:
    """Return a split's requests, each joined into one line.

    With `data.use_variants`, training songs also get their rewritten requests.
    `data.max_examples` keeps only the split's first songs.

    Args:
        settings: The run's settings.
        split: The split to read.

    Returns:
        One example per request, in file order.
    """
    requested = [
        (row, row.request)
        for row in _read_jsonl(settings.data_dir / "combined.jsonl", _SongRow)
        if row.split == split and row.request is not None
    ]
    add_variants = settings.data.use_variants and split == "training"
    examples = []
    for row, request in requested[: settings.data.max_examples]:
        texts = [_join_request(request)]
        if add_variants:
            texts += [variant.text for variant in row.variants]
        examples += [
            Example(settings.model.query_prefix + text, row.song_id) for text in texts
        ]
    return examples


def load_pairs(settings: Settings, split: Split) -> list[PairGroup]:
    """Return a split's scored pairs, grouped by anchor.

    `data.max_examples` keeps only the first anchors.

    Args:
        settings: The run's settings.
        split: The split to read.

    Returns:
        One group per anchor, in file order.
    """
    groups: dict[int, list[Candidate]] = {}
    for row in _read_jsonl(settings.data_dir / "pairs.jsonl", _PairRow):
        if row.split == split:
            groups.setdefault(row.anchor, []).append(
                Candidate(row.candidate, row.semantic, row.emotional, row.thematic)
            )
    pairs = [PairGroup(anchor, candidates) for anchor, candidates in groups.items()]
    return pairs[: settings.data.max_examples]


def _join_request(request: _Request) -> str:
    """Join a request's theme, mood words and scenario into one line."""
    return " ".join([request.theme, *request.mood, request.scenario])


def _read_jsonl[T: BaseModel](path: Path, row_type: type[T]) -> list[T]:
    """Parse each line of a JSONL file as `row_type`."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [row_type.model_validate_json(line) for line in lines]
