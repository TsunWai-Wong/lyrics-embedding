"""Tests for reading run folders and drawing the charts."""

import json
from pathlib import Path

import numpy as np
import pytest

from lyrics_embedding.report import (
    LossLog,
    Tradeoff,
    draw_hit_at_k,
    draw_loss,
    draw_quality_vs_latency,
    draw_serving_latency,
    load_hits,
    load_losses,
    load_serving,
    load_tradeoffs,
)


@pytest.fixture
def run_dirs(tmp_path: Path) -> list[Path]:
    """Write a base run with only metrics, a trained run with every file, and an empty folder."""
    base, trained, empty = tmp_path / "base", tmp_path / "trained", tmp_path / "empty"
    for run_dir, hit in [(base, {"1": 0.25, "2": 0.5}), (trained, {"1": 0.5, "2": 1})]:
        run_dir.mkdir()
        metrics = {"metrics": {"hit": hit, "mrr": 0.5, "ndcg": 0.5}}
        (run_dir / "metrics.json").write_text(json.dumps(metrics))
    (trained / "train_log.csv").write_text(
        "step,train_loss,val_loss\n1,0.9,\n2,0.7,1.2\n"
    )
    variants = {
        "fp32": {"request_ms": {"p50": 20.0, "p95": 30.0}, "metrics": {"mrr": 0.4}},
        "int8": {"request_ms": {"p50": 80.0, "p95": 95.0}, "metrics": {"mrr": 0.38}},
    }
    (trained / "benchmark.json").write_text(json.dumps({"model_variants": variants}))
    levels = {
        "1": {"request_ms": {"p50": 20.0, "p95": 25.0}, "requests_per_second": 50.0},
        "4": {"request_ms": {"p50": 30.0, "p95": 40.0}, "requests_per_second": 130.0},
    }
    (trained / "serving.json").write_text(json.dumps({"levels": levels}))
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


def test_load_tradeoffs(run_dirs: list[Path]) -> None:
    """Each variant's p50 latency and MRR are read, and runs without benchmark.json skipped."""
    assert load_tradeoffs(run_dirs) == {
        "trained": {"fp32": Tradeoff(20.0, 0.4), "int8": Tradeoff(80.0, 0.38)}
    }


def test_draw_quality_vs_latency(run_dirs: list[Path]) -> None:
    """The chart has one colour per run and one labelled point per variant."""
    axes = draw_quality_vs_latency(load_tradeoffs(run_dirs)).axes[0]
    assert [points.get_label() for points in axes.collections] == ["trained"]
    points = np.asarray(axes.collections[0].get_offsets())
    assert points.tolist() == [[20.0, 0.4], [80.0, 0.38]]
    assert [text.get_text() for text in axes.texts] == ["fp32", "int8"]
    assert axes.get_xlim()[0] == 0
    assert axes.get_ylim()[0] == 0


def test_load_serving(run_dirs: list[Path]) -> None:
    """p95 latency is read by int concurrency, and runs without serving.json skipped."""
    assert load_serving(run_dirs) == {"trained": {1: 25.0, 4: 40.0}}


def test_draw_serving_latency(run_dirs: list[Path]) -> None:
    """The chart has one line per run, through each level's p95 latency."""
    axes = draw_serving_latency(load_serving(run_dirs)).axes[0]
    (line,) = axes.lines
    assert line.get_label() == "trained"
    assert np.asarray(line.get_xydata()).tolist() == [[1, 25.0], [4, 40.0]]
    assert axes.get_xscale() == "log"
    assert axes.get_ylim()[0] == 0
