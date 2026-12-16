"""Tests for reading run folders and drawing the charts."""

import json
from pathlib import Path

import pytest

from lyrics_embedding.report import (
    LossLog,
    draw_hit_at_k,
    draw_loss,
    load_hits,
    load_losses,
)


@pytest.fixture
def run_dirs(tmp_path: Path) -> list[Path]:
    """Write a base run with only metrics, a trained run with both files, and an empty folder."""
    base, trained, empty = tmp_path / "base", tmp_path / "trained", tmp_path / "empty"
    for run_dir, hit in [(base, {"1": 0.25, "2": 0.5}), (trained, {"1": 0.5, "2": 1})]:
        run_dir.mkdir()
        metrics = {"metrics": {"hit": hit, "mrr": 0.5, "ndcg": 0.5}}
        (run_dir / "metrics.json").write_text(json.dumps(metrics))
    (trained / "train_log.csv").write_text(
        "step,train_loss,val_loss\n1,0.9,\n2,0.7,1.2\n"
    )
    empty.mkdir()
    return [base, trained, empty]


def test_load_hits(run_dirs: list[Path]) -> None:
    """hit@k is read with int keys, and a run without metrics.json is skipped."""
    assert load_hits(run_dirs) == {
        "base": {1: 0.25, 2: 0.5},
        "trained": {1: 0.5, 2: 1},
    }


def test_load_losses(run_dirs: list[Path]) -> None:
    """Runs without train_log.csv are skipped, and empty validation cells left out."""
    assert load_losses(run_dirs) == {
        "trained": LossLog(
            steps=[1, 2], train_loss=[0.9, 0.7], val_steps=[2], val_loss=[1.2]
        )
    }


def test_draw_hit_at_k(run_dirs: list[Path], tmp_path: Path) -> None:
    """The hit@k chart has one line per run and saves as a PNG."""
    figure = draw_hit_at_k(load_hits(run_dirs))
    assert [line.get_label() for line in figure.axes[0].lines] == ["base", "trained"]
    path = tmp_path / "hit_at_k.png"
    figure.savefig(path)
    assert path.read_bytes().startswith(b"\x89PNG")


def test_draw_loss(run_dirs: list[Path]) -> None:
    """The loss chart has a training and a validation line per run."""
    figure = draw_loss(load_losses(run_dirs))
    labels = [line.get_label() for line in figure.axes[0].lines]
    assert labels == ["trained training", "trained validation"]
