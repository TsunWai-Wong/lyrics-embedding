"""Test the anchor split and one training step on a tiny random copy of the smoke model."""

import csv
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from lyrics_embedding.config import Settings
from lyrics_embedding.data import PairGroup
from lyrics_embedding.train import split_anchors, train_model


@pytest.mark.parametrize(
    ("num_anchors", "num_steps", "sizes"), [(150, 56, {2, 3}), (2, 5, {0, 1})]
)
def test_split_anchors(num_anchors: int, num_steps: int, sizes: set[int]) -> None:
    """Each anchor is used once, in order, and step sizes differ by at most one."""
    groups = [PairGroup(anchor, []) for anchor in range(num_anchors)]
    steps = split_anchors(groups, num_steps)
    assert len(steps) == num_steps
    assert {len(step) for step in steps} == sizes
    assert [group for step in steps for group in step] == groups


@pytest.mark.parametrize("document_text", ["lyric", "both"])
def test_train_one_step(
    tiny_settings: Settings, monkeypatch: pytest.MonkeyPatch, document_text: str
) -> None:
    """One step on the CPU saves a checkpoint, logs both losses and changes the merged weights."""
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert tiny_settings.train is not None
    data = tiny_settings.data.model_copy(
        update={
            "document_text": document_text,
            "use_variants": False,
            "max_examples": 2,
        }
    )
    train = tiny_settings.train.model_copy(update={"batch_size": 2, "epochs": 1})
    settings = tiny_settings.model_copy(update={"data": data, "train": train})

    merged = train_model(settings)

    run_dir = settings.output_dir / settings.name
    assert (run_dir / "checkpoint-1" / "adapter_model.safetensors").exists()
    log_path = settings.results_dir / settings.name / "train_log.csv"
    with log_path.open() as file:
        [row] = list(csv.DictReader(file))
    assert row["step"] == "1"
    assert math.isfinite(float(row["train_loss"]))
    assert math.isfinite(float(row["val_loss"]))
    base = load_file(Path(settings.model.base) / "model.safetensors")
    trained = load_file(merged / "model.safetensors")
    assert base.keys() == trained.keys()
    assert any(not torch.equal(base[name], trained[name]) for name in base)
