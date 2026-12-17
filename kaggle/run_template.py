"""Run one config on Kaggle: clone the repo at a commit, sync it with uv, train, evaluate, quantize and benchmark.

`kaggle/push.sh` fills in the values at the bottom and saves the result as
`kaggle/build/run.py`.
"""

import os
import subprocess
import sys
from pathlib import Path


def main(
    run: str,
    commit: str,
    repo_url: str,
    encode_batch_size: str,
    cuda_alloc_conf: str,
    input_dir: Path,
    working_dir: Path,
    repo_dir: Path,
) -> None:
    """Train, evaluate, quantize and benchmark one config, and write `outputs/` and `results/` to `working_dir`.

    Args:
        run: The config's name, as in `configs/<run>.yaml`.
        commit: The git commit to run.
        repo_url: The repo to clone.
        encode_batch_size: `ENCODE_BATCH_SIZE` for this GPU.
        cuda_alloc_conf: `PYTORCH_CUDA_ALLOC_CONF` for every stage.
        input_dir: Where Kaggle attaches the datasets.
        working_dir: The folder Kaggle saves as the run's output.
        repo_dir: Where to clone the repo. It is outside `working_dir`, so the
            repo and its environment are not saved as output.
    """
    _run_command(["git", "clone", repo_url, str(repo_dir)])
    _run_command(["git", "checkout", commit], repo_dir)
    data_dir = next(input_dir.rglob("combined.jsonl")).parent
    (repo_dir / ".env").write_text(
        f"DATA_DIR={data_dir}\n"
        f"OUTPUT_DIR={working_dir / 'outputs'}\n"
        f"RESULTS_DIR={working_dir / 'results'}\n"
        f"ENCODE_BATCH_SIZE={encode_batch_size}\n"
    )

    uv = [sys.executable, "-m", "uv"]
    _run_command([sys.executable, "-m", "pip", "install", "uv"])
    _run_command([*uv, "sync", "--frozen"], repo_dir)
    # --frozen stops uv from rewriting uv.lock, which would mark the commit dirty.
    python = [*uv, "run", "--frozen", "python"]
    check = "import torch; print('CUDA:', torch.cuda.is_available()); assert torch.cuda.is_available()"
    _run_command([*python, "-c", check], repo_dir)
    # Training pads each batch to a different length, which fragments GPU memory.
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = cuda_alloc_conf
    config = f"configs/{run}.yaml"
    for stage in ["train", "evaluate", "quantize", "benchmark"]:
        module = f"lyrics_embedding.{stage}"
        _run_command([*python, "-m", module, "--config", config], repo_dir)


def _run_command(command: list[str], cwd: Path | None = None) -> None:
    """Print a command, run it, and stop if it fails."""
    print("$", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


if __name__ == "__main__":
    main(
        run="__RUN__",
        commit="__COMMIT__",
        repo_url="__REPO_URL__",
        encode_batch_size="__ENCODE_BATCH_SIZE__",
        cuda_alloc_conf="expandable_segments:True",
        input_dir=Path("/kaggle/input"),
        working_dir=Path("/kaggle/working"),
        repo_dir=Path("/tmp/repo"),
    )
