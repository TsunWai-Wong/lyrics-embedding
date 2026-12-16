# lyrics-embedding

This project finetunes Google's [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) with LoRA so that a playlist request in plain words, such as `受咗傷都要跑完比賽 熱血 堅持 練跑前熱身`, finds the right song by its lyrics. It trains on Kaggle's free T4 GPU, and is tested and charted on a Mac. Quantization, benchmarking and serving with vLLM come next.

The design and every decision behind it are in [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md).

## Results

Each of the 460 validation requests searches all 3,549 songs. hit@k is the share of requests whose song is in the top k. MRR and nDCG use the whole ranking.

| Run | Song text | Training | hit@1 | hit@10 | hit@30 | MRR | nDCG |
|---|---|---|---|---|---|---|---|
| `baseline` | lyric | none | 18.0% | 47.4% | 62.6% | 0.282 | 0.407 |
| `baseline_both` | lyric + summary | none | 27.6% | 60.4% | 76.3% | 0.393 | 0.509 |
| `exp01_lora_r16` | lyric | LoRA r16, in-batch loss | 27.4% | 58.9% | 75.0% | 0.383 | 0.499 |
| `exp02_pairs` | lyric | LoRA r16, in-batch + graded loss | 28.9% | 62.6% | 77.2% | 0.402 | 0.516 |
| `exp03_both` | lyric + summary | LoRA r16, in-batch loss | 37.4% | 72.6% | 84.6% | 0.488 | 0.590 |
| `exp04_both_pairs` | lyric + summary | LoRA r16, in-batch + graded loss | 37.4% | 75.0% | 85.4% | 0.495 | 0.597 |

![Validation hit@k for each run](results/figures/hit_at_k.png)

![Training and validation loss for each trained run](results/figures/loss.png)

Validation loss is measured every 37 steps and after the last step. The checkpoint with the lowest validation loss is the one merged. `exp02_pairs` adds half the graded loss to its total, so its curves sit higher than `exp01`'s: compare their shapes, not their levels.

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
uv run python -m lyrics_embedding.evaluate --config configs/baseline.yaml
```

**Training on Kaggle.** Kaggle clones the pushed commit, then trains, evaluates, quantizes and benchmarks one config on a T4. A config with `quantize: null` skips quantizing and benchmarking. First, log in once with `uv run kaggle auth login`, and upload `data/` as a private Kaggle Dataset named `lyrics-embedding-data`. Then commit and push to GitHub, and run:

```bash
kaggle/push.sh exp01_lora_r16                                                  # start the GPU run
uv run kaggle kernels status <kaggle-user>/lyrics-embedding-exp01-lora-r16    # running, finished or failed
kaggle/pull.sh exp01_lora_r16                                                  # bring outputs/ and results/ home
```

**Evaluation.** It scores the validation split unless it is given `--split test`. Score the test split only once, for the final model.

```bash
uv run python -m lyrics_embedding.evaluate --config configs/exp01_lora_r16.yaml
```

**Quantization.** It writes the fp32, fp16 and int8 variants of a run's model to `outputs/<run>/<variant>/` and prints each one's size. Kaggle runs it after evaluation.

```bash
uv run python -m lyrics_embedding.quantize --config configs/smoke.yaml
```

**Benchmark.** It runs each variant on the hardware it is meant for: fp32 and fp16 on the GPU, int8 on the CPU. It scores each one on the validation split with the evaluation code, and records its speed, memory and size. It also checks each variant's vectors for NaN and compares them with the fp32 vectors, and stores the song vectors as fp32, int8 and binary. It writes `results/<run>/benchmark.json`. Kaggle runs it after quantization.

```bash
uv run python -m lyrics_embedding.benchmark --config configs/smoke.yaml
```

**Charts.** It redraws `results/figures/` from the run folders in seconds. Leave out `--runs` to draw every run.

```bash
uv run python -m lyrics_embedding.report --runs baseline baseline_both exp01_lora_r16 exp02_pairs
```
