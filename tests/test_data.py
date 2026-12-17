"""Tests for reading the songs, requests and pairs from the real data files."""

from collections import Counter
from pathlib import Path

import pytest

from lyrics_embedding.config import Settings, load_settings
from lyrics_embedding.data import Split, load_examples, load_pairs, load_songs


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Load 0_baseline_lyric.yaml with `DATA_DIR` set to the repo's `data/` folder."""
    repo = Path(__file__).parents[1]
    env_path = tmp_path / ".env"
    env_path.write_text(
        f"DATA_DIR={repo / 'data'}\nOUTPUT_DIR=outputs\nRESULTS_DIR=results\nENCODE_BATCH_SIZE=2\n"
    )
    return load_settings(repo / "configs" / "0_baseline_lyric.yaml", env_path)


def _with_data(settings: Settings, **changes: object) -> Settings:
    """Return a copy of the settings with some `data` values changed."""
    data = settings.data.model_copy(update=changes)
    return settings.model_copy(update={"data": data})


def test_song_splits(settings: Settings) -> None:
    """Every split has its expected number of songs."""
    splits = Counter(song.split for song in load_songs(settings).values())
    assert splits == {"training": 582, "validation": 460, "test": 400, "corpus": 2107}


@pytest.mark.parametrize(
    ("document_text", "starts"),
    [
        ("lyric", ["曾狂想一路上金榜題名"]),
        ("summary", ["歌曲歌頌運動員般的追夢精神"]),
        ("both", ["曾狂想一路上金榜題名", "歌曲歌頌運動員般的追夢精神"]),
    ],
)
def test_song_texts(settings: Settings, document_text: str, starts: list[str]) -> None:
    """The song texts follow `data.document_text` and have the document prefix."""
    song = load_songs(_with_data(settings, document_text=document_text))[1781]
    for text, start in zip(song.texts, starts, strict=True):
        assert text.startswith(settings.model.document_prefix + start)


@pytest.mark.parametrize(
    ("split", "count"),
    [("training", 582), ("validation", 460), ("test", 400), ("corpus", 0)],
)
def test_request_counts(settings: Settings, split: Split, count: int) -> None:
    """Each song with a request gives one example."""
    assert len(load_examples(settings, split)) == count


def test_request_text(settings: Settings) -> None:
    """A request becomes one line with the query prefix."""
    examples = load_examples(settings, "test")
    request = next(example.request for example in examples if example.song_id == 1781)
    expected = "受咗傷都要跑完比賽 熱血 堅持 練跑前熱身"
    assert request == settings.model.query_prefix + expected


def test_variants(settings: Settings) -> None:
    """`use_variants` adds the 300 rewritten requests to training only."""
    settings = _with_data(settings, use_variants=True)
    assert len(load_examples(settings, "training")) == 582 + 300
    assert len(load_examples(settings, "validation")) == 460


def test_pair_counts(settings: Settings) -> None:
    """There are 200 anchors with 4 candidates each: 800 pairs."""
    training = load_pairs(settings, "training")
    validation = load_pairs(settings, "validation")
    assert (len(training), len(validation)) == (150, 50)
    assert all(len(group.candidates) == 4 for group in training + validation)
    assert sum(len(group.candidates) for group in training + validation) == 800


@pytest.mark.parametrize("split", ["training", "validation"])
def test_pairs_stay_in_split(settings: Settings, split: Split) -> None:
    """No pair mixes splits."""
    songs = load_songs(settings)
    for group in load_pairs(settings, split):
        ids = [group.anchor, *(candidate.song_id for candidate in group.candidates)]
        assert {songs[song_id].split for song_id in ids} == {split}


def test_max_examples(settings: Settings) -> None:
    """`max_examples` keeps the first songs, and their variants."""
    settings = _with_data(settings, use_variants=True, max_examples=32)
    training = load_examples(settings, "training")
    assert len({example.song_id for example in training}) == 32
    assert len(training) > 32
    assert len(load_examples(settings, "validation")) == 32
    assert len(load_pairs(settings, "training")) == 32
