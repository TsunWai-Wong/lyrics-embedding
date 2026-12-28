# Commands

## Setup

1. Install [uv](https://docs.astral.sh/uv/). `uv run` installs Python 3.14 and the locked packages on first use.
2. Copy `.env.example` to `.env` and fill it in.
3. Put `combined.jsonl` and `pairs.jsonl` in `DATA_DIR`. The data is not in the repo.

## Run each stage

Every stage reads one config from `configs/` and writes to `outputs/<run>/` (models) and `results/<run>/` (numbers).

**Tests.** Run them before every push.

```bash
uv run pytest
```

**Smoke run.** It trains on 4 songs on the Mac in about a minute and catches bugs before you spend GPU hours.

```bash
uv run python -m lyrics_embedding.train --config configs/smoke.yaml
uv run python -m lyrics_embedding.evaluate --config configs/smoke.yaml
```

**Baseline.** It scores the base model with no training.

```bash
uv run python -m lyrics_embedding.evaluate --config configs/0_baseline_lyric.yaml
```

**Training on Kaggle.** Kaggle clones the pushed commit, then trains, evaluates, quantizes and benchmarks one config on a T4. A config with `quantize: null` skips quantizing and benchmarking. First, log in once with `uv run kaggle auth login`, and upload `data/` as a private Kaggle Dataset named `lyrics-embedding-data`. Then commit and push to GitHub, and run:

```bash
kaggle/push.sh 1_inbatch_lyric                                                 # start the GPU run
uv run kaggle kernels status <kaggle-user>/lyrics-embedding-1-inbatch-lyric   # running, finished or failed
kaggle/pull.sh 1_inbatch_lyric                                                 # bring outputs/ and results/ home
```

Kaggle names hold only letters, numbers and hyphens, so the kernel's name turns each `_` and `+` in the run's name into `-`.

**Evaluation.** It scores the validation split unless it is given `--split test`. Score the test split only once, for the final model. On Kaggle, `test` scores the model an earlier Kaggle run trained, such as run 3's from its old kernel name, and writes `results/<run>/metrics_test.json`. `pull.sh` doesn't fetch it: download the kernel's output and copy that file home.

```bash
uv run python -m lyrics_embedding.evaluate --config configs/1_inbatch_lyric.yaml
kaggle/push.sh 3_inbatch_lyric+summary test lyrics-embedding-exp03-both         # test split, on a T4
uv run kaggle kernels output <kaggle-user>/lyrics-embedding-3-inbatch-lyric-summary-test -p kaggle/build/output/3_inbatch_lyric+summary-test
```

**Quantization.** It writes the fp32, fp16 and int8 variants of a run's model to `outputs/<run>/<variant>/` and prints each one's size. Kaggle runs it after evaluation.

```bash
uv run python -m lyrics_embedding.quantize --config configs/smoke.yaml
```

**Benchmark.** It runs each variant on the hardware it is meant for: fp32 and fp16 on the GPU, int8 on the CPU. It scores each one on the validation split with the evaluation code, and records its speed, memory and size. It also checks each variant's vectors for NaN and compares them with the fp32 vectors, and stores the song vectors as fp32, int8 and binary. It writes `results/<run>/benchmark.json`. Kaggle runs it after quantization.

```bash
uv run python -m lyrics_embedding.benchmark --config configs/smoke.yaml
```

**Serving.** `serving/serve.sh` serves a run's merged model in fp16 through vLLM's `/v1/embeddings` endpoint, and Ctrl+C stops it. fp32 needs more GPU shared memory than the T4 has. `serving.client` checks that the served vectors match the ones `evaluate.py` makes. `serving.load_test` scores the server on the validation split, counts NaN vectors, and times requests at rising concurrency. It writes `results/<run>/serving.json`. Both need `SERVER_URL` in `.env`. vLLM needs Linux and an NVIDIA GPU, so from the Mac, run both on Kaggle with `serve`. That serves the model an earlier Kaggle run trained, such as run 3's from its old kernel name. `pull.sh` with `serve` copies only `serving.json` home.

```bash
serving/serve.sh 3_inbatch_lyric+summary                                         # Linux GPU only
uv run python -m serving.client --config configs/3_inbatch_lyric+summary.yaml
uv run python -m serving.load_test --config configs/3_inbatch_lyric+summary.yaml
kaggle/push.sh 3_inbatch_lyric+summary serve lyrics-embedding-exp03-both         # both on a T4
uv run kaggle kernels status <kaggle-user>/lyrics-embedding-3-inbatch-lyric-summary-serve
kaggle/pull.sh 3_inbatch_lyric+summary serve                                     # bring serving.json home
```

**Charts.** It redraws `results/figures/` from the run folders in seconds. Leave out `--runs` to draw every run.

```bash
uv run python -m lyrics_embedding.report --runs 0_baseline_lyric 0_baseline_lyric+summary 1_inbatch_lyric 2_inbatch+graded_lyric 3_inbatch_lyric+summary 4_inbatch+graded_lyric+summary
```
