"""Draw the charts that compare runs, from the run folders in `RESULTS_DIR`."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter

from lyrics_embedding.config import load_results_dir


@dataclass(frozen=True)
class LossLog:
    """A run's losses from `train_log.csv`. Only some steps have a validation loss."""

    steps: list[int]
    train_loss: list[float]
    val_steps: list[int]
    val_loss: list[float]


@dataclass(frozen=True)
class Tradeoff:
    """A model variant's median request latency and its validation MRR."""

    request_ms: float
    mrr: float


def load_hits(run_dirs: list[Path]) -> dict[str, dict[int, float]]:
    """Read hit@k from each run's `metrics.json`, skipping runs without one.

    Args:
        run_dirs: The run folders, in the order they are drawn.

    Returns:
        For each run, hit@k by k.
    """
    hits = {}
    for run, path in _find_files(run_dirs, "metrics.json").items():
        hit = json.loads(path.read_text())["metrics"]["hit"]
        hits[run] = {int(k): value for k, value in hit.items()}
    return hits


def load_losses(run_dirs: list[Path]) -> dict[str, LossLog]:
    """Read each run's `train_log.csv`, skipping runs without one.

    Args:
        run_dirs: The run folders, in the order they are drawn.

    Returns:
        For each run, its losses.
    """
    losses = {}
    for run, path in _find_files(run_dirs, "train_log.csv").items():
        with path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        val_rows = [row for row in rows if row["val_loss"]]
        losses[run] = LossLog(
            steps=[int(row["step"]) for row in rows],
            train_loss=[float(row["train_loss"]) for row in rows],
            val_steps=[int(row["step"]) for row in val_rows],
            val_loss=[float(row["val_loss"]) for row in val_rows],
        )
    return losses


def load_tradeoffs(run_dirs: list[Path]) -> dict[str, dict[str, Tradeoff]]:
    """Read each variant's latency and MRR from each run's `benchmark.json`, skipping runs without one.

    Args:
        run_dirs: The run folders, in the order they are drawn.

    Returns:
        For each run, each variant's p50 latency and MRR.
    """
    tradeoffs = {}
    for run, path in _find_files(run_dirs, "benchmark.json").items():
        variants = json.loads(path.read_text())["model_variants"]
        tradeoffs[run] = {
            variant: Tradeoff(result["request_ms"]["p50"], result["metrics"]["mrr"])
            for variant, result in variants.items()
        }
    return tradeoffs


def load_serving(run_dirs: list[Path]) -> dict[str, dict[int, float]]:
    """Read p95 request latency at each concurrency level from each run's `serving.json`, skipping runs without one.

    Args:
        run_dirs: The run folders, in the order they are drawn.

    Returns:
        For each run, p95 latency in ms by concurrency level.
    """
    latencies = {}
    for run, path in _find_files(run_dirs, "serving.json").items():
        levels = json.loads(path.read_text())["levels"]
        latencies[run] = {
            int(level): result["request_ms"]["p95"] for level, result in levels.items()
        }
    return latencies


def draw_hit_at_k(hits: dict[str, dict[int, float]]) -> Figure:
    """Draw validation hit@k against k, one line per run.

    Args:
        hits: For each run, hit@k by k.

    Returns:
        The chart.
    """
    figure = Figure()
    axes = figure.subplots()
    for run, hit in hits.items():
        axes.plot(list(hit), list(hit.values()), label=run)
    axes.set(xlabel="k", ylabel="hit@k", ylim=(0, 1), title="Validation hit@k")
    axes.grid(True)
    axes.legend()
    return figure


def draw_loss(losses: dict[str, LossLog]) -> Figure:
    """Draw training and validation loss over steps, one colour per run.

    Args:
        losses: For each run, its losses.

    Returns:
        The chart.
    """
    figure = Figure()
    axes = figure.subplots()
    for index, (run, loss) in enumerate(losses.items()):
        color = f"C{index}"
        axes.plot(loss.steps, loss.train_loss, color=color, label=f"{run} training")
        axes.plot(
            loss.val_steps,
            loss.val_loss,
            color=color,
            linestyle="--",
            marker="o",
            label=f"{run} validation",
        )
    axes.set(xlabel="step", ylabel="loss", title="Training and validation loss")
    axes.grid(True)
    axes.legend()
    return figure


def draw_quality_vs_latency(tradeoffs: dict[str, dict[str, Tradeoff]]) -> Figure:
    """Draw validation MRR against request latency, one point per variant and one colour per run.

    Both axes start at 0.

    Args:
        tradeoffs: For each run, each variant's p50 latency and MRR.

    Returns:
        The chart.
    """
    figure = Figure()
    axes = figure.subplots()
    for run, variants in tradeoffs.items():
        points = list(variants.values())
        latencies = [point.request_ms for point in points]
        axes.scatter(latencies, [point.mrr for point in points], label=run)
        for variant, point in variants.items():
            axes.annotate(
                variant,
                (point.request_ms, point.mrr),
                xytext=(-4, 4),
                textcoords="offset points",
                ha="right",
            )
    # Count the origin as data, so both axes start at 0 with room above the points.
    axes.update_datalim([(0, 0)])
    axes.autoscale_view()
    axes.set_xlim(left=0)
    axes.set_ylim(bottom=0)
    axes.set(
        xlabel="p50 request latency (ms)",
        ylabel="MRR",
        title="Validation MRR vs request latency",
    )
    axes.grid(True)
    axes.legend()
    return figure


def draw_serving_latency(latencies: dict[str, dict[int, float]]) -> Figure:
    """Draw p95 request latency against concurrent requests, one line per run.

    The x axis doubles at each step, and the y axis starts at 0.

    Args:
        latencies: For each run, p95 latency in ms by concurrency level.

    Returns:
        The chart.
    """
    figure = Figure()
    axes = figure.subplots()
    for run, latency in latencies.items():
        axes.plot(list(latency), list(latency.values()), marker="o", label=run)
    axes.set_xscale("log", base=2)
    axes.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
    axes.set_ylim(bottom=0)
    axes.set(
        xlabel="concurrent requests",
        ylabel="p95 request latency (ms)",
        title="Serving latency under load",
    )
    axes.grid(True)
    axes.legend()
    return figure


def main() -> None:
    """Redraw every chart into `RESULTS_DIR/figures/`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", nargs="+", help="The runs to draw. Leave out for every run folder."
    )
    args = parser.parse_args()
    results_dir = load_results_dir()
    figures_dir = results_dir / "figures"
    run_dirs = (
        [results_dir / run for run in args.runs]
        if args.runs
        else sorted(
            path
            for path in results_dir.iterdir()
            if path.is_dir() and path != figures_dir
        )
    )
    figures_dir.mkdir(exist_ok=True)
    draw_loss(load_losses(run_dirs)).savefig(figures_dir / "loss.png")
    draw_hit_at_k(load_hits(run_dirs)).savefig(figures_dir / "hit_at_k.png")
    draw_quality_vs_latency(load_tradeoffs(run_dirs)).savefig(
        figures_dir / "quality_vs_latency.png"
    )
    draw_serving_latency(load_serving(run_dirs)).savefig(
        figures_dir / "serving_latency.png"
    )
    print(f"Wrote the charts to {figures_dir}")


def _find_files(run_dirs: list[Path], name: str) -> dict[str, Path]:
    """Return each run's file called `name`, and print the runs that lack it."""
    files = {}
    for run_dir in run_dirs:
        path = run_dir / name
        if path.exists():
            files[run_dir.name] = path
        else:
            print(f"Skipping {run_dir.name}: no {name}")
    return files


if __name__ == "__main__":
    main()
