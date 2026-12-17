"""Run one config on Kaggle: clone the repo at a commit, sync it with uv, then train, test or serve.

`kaggle/push.sh` fills in the values at the bottom and saves the result as
`kaggle/build/run.py`.
"""

import contextlib
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def main(
    run: str,
    commit: str,
    repo_url: str,
    mode: str,
    encode_batch_size: str,
    cuda_alloc_conf: str,
    server_url: str,
    gpu_memory_utilization: float,
    startup_timeout: float,
    poll_interval: float,
    input_dir: Path,
    working_dir: Path,
    repo_dir: Path,
) -> None:
    """Train, test or serve one config.

    `train` trains, evaluates, quantizes and benchmarks, and writes `outputs/`
    and `results/` to `working_dir`. `test` scores the merged model of an
    attached training run on the test split, which writes `results/`. `serve`
    serves that model, checks its vectors with `serving/client.py`, and
    load-tests it with `serving/load_test.py`, which writes `results/`.

    Args:
        run: The config's name, as in `configs/<run>.yaml`.
        commit: The git commit to run.
        repo_url: The repo to clone.
        mode: `train`, `test` or `serve`.
        encode_batch_size: `ENCODE_BATCH_SIZE` for this GPU.
        cuda_alloc_conf: `PYTORCH_CUDA_ALLOC_CONF` for the training stages.
        server_url: Where vLLM listens.
        gpu_memory_utilization: The share of GPU memory vLLM may take. The rest
            is left for the reference model in `client.py`.
        startup_timeout: How many seconds vLLM may take to start.
        poll_interval: How many seconds to wait between health checks.
        input_dir: Where Kaggle attaches the datasets and kernel outputs.
        working_dir: The folder Kaggle saves as the run's output.
        repo_dir: Where to clone the repo. It is outside `working_dir`, so the
            repo and its environment are not saved as output.
    """
    _run_command(["git", "clone", repo_url, str(repo_dir)])
    _run_command(["git", "checkout", commit], repo_dir)
    data_dir = next(input_dir.rglob("combined.jsonl")).parent
    # An attached model stays out of `working_dir`, so Kaggle doesn't save it again.
    output_dir = repo_dir / "outputs" if mode != "train" else working_dir / "outputs"
    (repo_dir / ".env").write_text(
        f"DATA_DIR={data_dir}\n"
        f"OUTPUT_DIR={output_dir}\n"
        f"RESULTS_DIR={working_dir / 'results'}\n"
        f"ENCODE_BATCH_SIZE={encode_batch_size}\n"
        f"SERVER_URL={server_url}\n"
    )

    uv = [sys.executable, "-m", "uv"]
    _run_command([sys.executable, "-m", "pip", "install", "uv"])
    _run_command([*uv, "sync", "--frozen"], repo_dir)
    # --frozen stops uv from rewriting uv.lock, which would mark the commit dirty.
    python = [*uv, "run", "--frozen", "python"]
    check = "import torch; print('CUDA:', torch.cuda.is_available()); assert torch.cuda.is_available()"
    _run_command([*python, "-c", check], repo_dir)
    config = f"configs/{run}.yaml"

    if mode != "train":
        merged = output_dir / run / "merged"
        merged.parent.mkdir(parents=True)
        # The training run may have saved it under an older name for the run.
        merged.symlink_to(next(input_dir.rglob("merged")))

    if mode == "test":
        evaluate = [*python, "-m", "lyrics_embedding.evaluate", "--config", config]
        _run_command([*evaluate, "--split", "test"], repo_dir)
        return

    if mode == "serve":
        _run_command([*uv, "sync", "--frozen", "--project", "serving"], repo_dir)
        serve = ["serving/serve.sh", run]
        serve += ["--gpu-memory-utilization", str(gpu_memory_utilization)]
        checks = [
            [*python, "-m", f"serving.{script}", "--config", config]
            for script in ["client", "load_test"]
        ]
        _check_server(
            serve, checks, repo_dir, server_url, startup_timeout, poll_interval
        )
        return

    # Training pads each batch to a different length, which fragments GPU memory.
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = cuda_alloc_conf
    for stage in ["train", "evaluate", "quantize", "benchmark"]:
        module = f"lyrics_embedding.{stage}"
        _run_command([*python, "-m", module, "--config", config], repo_dir)


def _check_server(
    serve: list[str],
    checks: list[list[str]],
    repo_dir: Path,
    server_url: str,
    startup_timeout: float,
    poll_interval: float,
) -> None:
    """Start the server, run each check in turn once it is up, and always stop the server."""
    print("$", " ".join(serve), flush=True)
    # Its own process group, so stopping it also stops vLLM's worker processes.
    server = subprocess.Popen(serve, cwd=repo_dir, start_new_session=True)
    try:
        _wait_for_server(server, f"{server_url}/health", startup_timeout, poll_interval)
        for check in checks:
            _run_command(check, repo_dir)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(server.pid, signal.SIGTERM)
        server.wait()


def _wait_for_server(
    server: subprocess.Popen[bytes], url: str, timeout: float, interval: float
) -> None:
    """Wait until `url` answers. Stop if the server exits or `timeout` seconds pass."""
    deadline = time.monotonic() + timeout
    while server.poll() is None:
        try:
            with urllib.request.urlopen(url, timeout=interval):
                return
        except OSError:
            if time.monotonic() > deadline:
                raise TimeoutError(f"{url} didn't answer in {timeout:.0f} s.") from None
            time.sleep(interval)
    raise RuntimeError(f"The server stopped with exit code {server.returncode}.")


def _run_command(command: list[str], cwd: Path | None = None) -> None:
    """Print a command, run it, and stop if it fails."""
    print("$", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


if __name__ == "__main__":
    main(
        run="__RUN__",
        commit="__COMMIT__",
        repo_url="__REPO_URL__",
        mode="__MODE__",
        encode_batch_size="__ENCODE_BATCH_SIZE__",
        cuda_alloc_conf="expandable_segments:True",
        server_url="http://localhost:8000",
        gpu_memory_utilization=0.5,
        startup_timeout=1200.0,
        poll_interval=10.0,
        input_dir=Path("/kaggle/input"),
        working_dir=Path("/kaggle/working"),
        repo_dir=Path("/tmp/repo"),
    )
