"""Train the embedding model on the in-batch and graded losses."""

import argparse
import csv
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import batch_to_device
from torch import Tensor

from lyrics_embedding.config import (
    ModelSettings,
    PairsSettings,
    Settings,
    TrainSettings,
    load_settings,
)
from lyrics_embedding.data import (
    Example,
    PairGroup,
    Song,
    load_examples,
    load_pairs,
    load_songs,
)
from lyrics_embedding.model import (
    add_lora,
    empty_cache,
    enable_checkpointing,
    load_lora,
    load_model,
    merge_lora,
    save_lora,
    save_model,
)

type Step = tuple[list[Example], list[PairGroup]]
type LogRow = tuple[int, float, float | None]


def compute_loss(similarities: Tensor, targets: Tensor, temperature: float) -> Tensor:
    """Return the cross-entropy of each row's similarities against its targets.

    Args:
        similarities: Cosine similarities, one row per query.
        targets: Target probabilities, the same shape as `similarities`.
        temperature: `train.temperature`. The similarities are divided by it.

    Returns:
        The mean cross-entropy over the rows.
    """
    return F.cross_entropy(similarities / temperature, targets)


def build_inbatch_targets(song_ids: list[int]) -> Tensor:
    """Return targets that put 100% on each request's own song.

    A song is in the batch twice when its request and a variant of it land
    together. Both copies are right, so the target is split between them.

    Args:
        song_ids: The song of each request in the batch, in batch order.

    Returns:
        One row per request and one column per song, each row summing to 1.
    """
    ids = torch.tensor(song_ids)
    matches = (ids[:, None] == ids[None, :]).float()
    return matches / matches.sum(dim=1, keepdim=True)


def build_graded_targets(groups: list[PairGroup], pairs: PairsSettings) -> Tensor:
    """Return targets spread over each anchor's candidates by their scores.

    Each candidate's three scores are combined into a weighted mean with
    `pairs.score_weights`, divided by `pairs.target_temperature` and passed
    through softmax.

    Args:
        groups: The anchors. Each needs the same number of candidates.
        pairs: The run's `pairs` settings.

    Returns:
        One row per anchor, one column per candidate, in `candidates` order.
    """
    weights = pairs.score_weights
    total = weights.semantic + weights.emotional + weights.thematic
    scores = torch.tensor(
        [
            [
                (
                    weights.semantic * candidate.semantic
                    + weights.emotional * candidate.emotional
                    + weights.thematic * candidate.thematic
                )
                / total
                for candidate in group.candidates
            ]
            for group in groups
        ]
    )
    return torch.softmax(scores / pairs.target_temperature, dim=1)


def combine_losses(inbatch: Tensor, graded: Tensor, weight: float) -> Tensor:
    """Return the total loss, `inbatch + weight × graded`.

    Args:
        inbatch: The in-batch loss.
        graded: The graded loss.
        weight: `pairs.weight`.

    Returns:
        The total loss.
    """
    return inbatch + weight * graded


def split_anchors(groups: list[PairGroup], num_steps: int) -> list[list[PairGroup]]:
    """Split the anchors evenly across an epoch's steps.

    Step sizes differ by at most one. When there are fewer anchors than
    steps, some steps get none.

    Args:
        groups: The anchors, in the order to use them.
        num_steps: The number of steps in the epoch.

    Returns:
        One list of anchors per step.
    """
    size = len(groups)
    return [
        groups[i * size // num_steps : (i + 1) * size // num_steps]
        for i in range(num_steps)
    ]


def train_model(settings: Settings) -> Path:
    """Train LoRA, and save the checkpoint with the lowest validation loss merged.

    A checkpoint is saved every `train.checkpoint_every_steps` steps and after
    the last step, in `OUTPUT_DIR/<name>/`.

    Args:
        settings: The run's settings. `lora`, `train` and `pairs` must be set.

    Returns:
        The merged model's folder.
    """
    if settings.lora is None or settings.train is None or settings.pairs is None:
        raise ValueError(f"{settings.name} has no lora, train or pairs settings.")
    train, pairs = settings.train, settings.pairs
    songs = load_songs(settings)
    examples = load_examples(settings, "training")
    groups = load_pairs(settings, "training")
    val_steps = _make_steps(
        load_examples(settings, "validation"),
        load_pairs(settings, "validation"),
        train.batch_size,
    )

    torch.manual_seed(train.seed)
    model = load_model(settings)
    max_seq_length = model.max_seq_length
    enable_checkpointing(model)
    add_lora(model, settings.lora)
    optimizer = torch.optim.AdamW(
        [weight for weight in model.parameters() if weight.requires_grad], lr=train.lr
    )
    model.train()

    run_dir = settings.output_dir / settings.name
    log_path = settings.results_dir / settings.name / "train_log.csv"
    last_step = train.epochs * math.ceil(len(examples) / train.batch_size)
    log: list[LogRow] = []
    best_step, best_loss = 0, math.inf
    for _ in range(train.epochs):
        steps = _make_steps(_shuffle(examples), _shuffle(groups), train.batch_size)
        for batch, anchors in steps:
            loss = _compute_step_loss(
                model, batch, anchors, songs, settings.model, train, pairs
            )
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            empty_cache(model)
            step = len(log) + 1
            val_loss = None
            if step % train.checkpoint_every_steps == 0 or step == last_step:
                save_lora(model, run_dir / f"checkpoint-{step}")
                val_loss = _compute_val_loss(
                    model, val_steps, songs, settings.model, train, pairs
                )
                if val_loss < best_loss:
                    best_step, best_loss = step, val_loss
            log.append((step, loss.item(), val_loss))
            _write_log(log_path, log)
            print(f"step {step}/{last_step}: train {loss.item():.4f}, val {val_loss}")

    if model.device.type == "cuda":
        allocated = torch.cuda.max_memory_allocated(model.device) / 2**30
        reserved = torch.cuda.max_memory_reserved(model.device) / 2**30
        print(f"Peak GPU memory: {allocated:.2f} GiB used, {reserved:.2f} GiB reserved")
    print(f"Merging checkpoint-{best_step}, validation loss {best_loss:.4f}")
    load_lora(model, run_dir / f"checkpoint-{best_step}")
    merge_lora(model)
    # Encoding changed the length limit, and the saved tokenizer would keep it.
    model.max_seq_length = max_seq_length
    save_model(model, run_dir / "merged")
    return run_dir / "merged"


def main() -> None:
    """Train a run's model and save it merged."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    path = train_model(load_settings(args.config))
    print(f"Wrote {path}")


def _shuffle[T](items: list[T]) -> list[T]:
    """Return the items in a random order from torch's seeded generator."""
    return [items[i] for i in torch.randperm(len(items)).tolist()]


def _make_steps(
    examples: list[Example], groups: list[PairGroup], batch_size: int
) -> list[Step]:
    """Cut the requests into batches and split the anchors across them."""
    batches = [
        examples[start : start + batch_size]
        for start in range(0, len(examples), batch_size)
    ]
    return list(zip(batches, split_anchors(groups, len(batches)), strict=True))


def _compute_step_loss(
    model: SentenceTransformer,
    batch: list[Example],
    anchors: list[PairGroup],
    songs: dict[int, Song],
    settings: ModelSettings,
    train: TrainSettings,
    pairs: PairsSettings,
) -> Tensor:
    """Return `in-batch + pairs.weight × graded` for one step.

    The graded loss is skipped when the step has no anchors or `pairs.weight` is 0.
    Each anchor is compared only with its own candidates.
    """
    song_ids = [example.song_id for example in batch]
    requests = _encode(
        model, [example.request for example in batch], settings.query_max_length
    )
    answers = _encode_songs(
        model, [songs[i] for i in song_ids], settings.document_max_length
    )
    targets = build_inbatch_targets(song_ids).to(requests.device)
    loss = compute_loss(requests @ answers.T, targets, train.temperature)
    if not anchors or pairs.weight == 0:
        return loss

    group_songs = [
        songs[song_id]
        for group in anchors
        for song_id in [group.anchor, *(c.song_id for c in group.candidates)]
    ]
    vectors = _encode_songs(model, group_songs, settings.document_max_length)
    vectors = vectors.view(len(anchors), -1, vectors.shape[1])
    similarities = (vectors[:, :1] * vectors[:, 1:]).sum(dim=2)
    targets = build_graded_targets(anchors, pairs).to(similarities.device)
    graded = compute_loss(similarities, targets, train.temperature)
    return combine_losses(loss, graded, pairs.weight)


def _compute_val_loss(
    model: SentenceTransformer,
    steps: list[Step],
    songs: dict[int, Song],
    settings: ModelSettings,
    train: TrainSettings,
    pairs: PairsSettings,
) -> float:
    """Return the mean step loss over the validation split, without gradients."""
    model.eval()
    losses = []
    with torch.no_grad():
        for batch, anchors in steps:
            losses.append(
                _compute_step_loss(
                    model, batch, anchors, songs, settings, train, pairs
                ).item()
            )
            empty_cache(model)
    model.train()
    return sum(losses) / len(losses)


def _encode(model: SentenceTransformer, texts: list[str], max_length: int) -> Tensor:
    """Encode texts into unit-length fp32 vectors, keeping gradients."""
    model.max_seq_length = max_length
    features = batch_to_device(model.preprocess(texts), model.device)
    return model(features)["sentence_embedding"].float()


def _encode_songs(
    model: SentenceTransformer, songs: list[Song], max_length: int
) -> Tensor:
    """Encode each song as the sum of its text vectors, normalized, keeping gradients.

    Each text position is encoded in its own call, so summaries are not padded
    to their lyric's length.
    """
    vectors = [
        _encode(model, list(texts), max_length)
        for texts in zip(*(song.texts for song in songs), strict=True)
    ]
    return F.normalize(torch.stack(vectors).sum(dim=0), dim=1)


def _write_log(path: Path, rows: list[LogRow]) -> None:
    """Write each step's training loss, and validation loss where there is one, as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["step", "train_loss", "val_loss"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
