# lyrics-embedding

This project finetunes Google's [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) with LoRA so that a playlist request in plain words, such as `受咗傷都要跑完比賽 熱血 堅持 練跑前熱身`, finds the right song by its lyrics. It trains on Kaggle's free T4 GPU, and is tested and charted on a Mac. The chosen model, `3_inbatch_lyric+summary`, is also quantized, benchmarked, and served with vLLM in fp16 on the T4.

The design and every decision behind it are in [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md).

## Results

Each of the 460 validation requests searches all 3,549 songs. hit@k is the share of requests whose song is in the top k. MRR and nDCG use the whole ranking.

Each run is named `<number>_<training>_<song text>`. `baseline` is the base model with no training. `inbatch` trains with the in-batch loss, and `inbatch+graded` adds the graded loss from `pairs.jsonl`. Every trained run stores its changes as a LoRA of rank 16.

| Run | Song text | Training | hit@1 | hit@10 | hit@30 | MRR | nDCG |
|---|---|---|---|---|---|---|---|
| `0_baseline_lyric` | lyric | none | 18.0% | 47.4% | 62.6% | 0.282 | 0.407 |
| `0_baseline_lyric+summary` | lyric + summary | none | 27.6% | 60.4% | 76.3% | 0.393 | 0.509 |
| `1_inbatch_lyric` | lyric | LoRA r16, in-batch loss | 27.4% | 58.9% | 75.0% | 0.383 | 0.499 |
| `2_inbatch+graded_lyric` | lyric | LoRA r16, in-batch + graded loss | 28.9% | 62.6% | 77.2% | 0.402 | 0.516 |
| `3_inbatch_lyric+summary` | lyric + summary | LoRA r16, in-batch loss | 37.8% | 71.3% | 84.6% | 0.489 | 0.591 |
| `4_inbatch+graded_lyric+summary` | lyric + summary | LoRA r16, in-batch + graded loss | 37.4% | 75.0% | 85.4% | 0.495 | 0.597 |

![Validation hit@k for each run](results/figures/hit_at_k.png)

![Training and validation loss for each trained run](results/figures/loss.png)

Validation loss is measured every 37 steps and after the last step. The checkpoint with the lowest validation loss is the one merged. The `inbatch+graded` runs add half the graded loss to their total, so their curves sit higher than the `inbatch` runs': compare their shapes, not their levels.

### Final test

The final model was picked on the validation split alone. `4_inbatch+graded_lyric+summary` scores 0.006 MRR more than `3_inbatch_lyric+summary`, but a gap under 0.02 counts as no difference, so the simpler run, without the graded loss, wins. `3_inbatch_lyric+summary` was then scored once on the 400 test requests, each searching all 3,549 songs. Nothing was tuned after that.

| Split | Requests | hit@1 | hit@10 | hit@30 | MRR | nDCG |
|---|---|---|---|---|---|---|
| validation | 460 | 37.8% | 71.3% | 84.6% | 0.489 | 0.591 |
| test | 400 | 47.0% | 75.8% | 87.5% | 0.574 | 0.659 |

The test score is higher on every metric. The two splits were built in different ways. The validation requests come from pop-can's evaluation set. The test requests were written for this dataset from each song's lyric, and only for songs with no near-copy or same-title version in the catalog. So the test is likely easier, and the two numbers shouldn't be compared directly. Compare models on the same split.

### Quantization

`3_inbatch_lyric+summary` is the model to serve. Each variant runs on the hardware it is meant for and is scored on the validation split. Request latency is the median time to encode one request on its own. Lowest cosine is the worst match between a variant's vector and the fp32 vector for the same text.

| Variant | Runs on | Size | Request latency (p50) | Songs indexed per second | MRR | Lowest cosine to fp32 |
|---|---|---|---|---|---|---|
| fp32 | T4 GPU | 3,010 MB | 48 ms | 13.0 | 0.489 | 1.000 |
| fp16 | T4 GPU | 1,521 MB | 56 ms | 30.4 | 0.490 | 0.9995 |
| int8 | CPU | 311 MB | 56 ms | 0.86 | 0.467 | 0.813 |

fp16 gives no NaN vectors and the same quality. int8 loses 0.022 MRR. One short request is too little work for faster math to help, so request latency is about the same for all three. Indexing songs of hundreds of tokens is where the GPU and fp16 win. The fp32 and fp16 sizes include the model's unused image and audio parts; int8 holds only the text part.

![Validation MRR against request latency for each variant](results/figures/quality_vs_latency.png)

The stored song vectors were also shrunk, with the fp32 model:

| Stored vectors | Index size | MRR |
|---|---|---|
| fp32 | 10.9 MB | 0.489 |
| int8 | 2.7 MB | 0.490 |
| binary | 0.34 MB | 0.467 |

### Serving

vLLM serves `3_inbatch_lyric+summary` in fp16 on the T4, through its `/v1/embeddings` endpoint. fp32 doesn't fit: vLLM's attention needs more GPU shared memory than the T4 has. The served model is scored on the validation split with the evaluation code. It is compared here with the transformers benchmark above. Request latency is the time to encode one request, sent on its own. For vLLM, that includes an HTTP round trip on the same machine.

| Server | Format | MRR | NaN vectors | Request latency (p50) | Request latency (p95) |
|---|---|---|---|---|---|
| transformers | fp32 | 0.489 | 0 | 48 ms | 54 ms |
| transformers | fp16 | 0.490 | 0 | 56 ms | 60 ms |
| vLLM | fp16 | 0.490 | 0 | 12 ms | 14 ms |

vLLM keeps fp16's quality, with no NaN vectors, and answers one request 4 times faster than transformers, even with HTTP on top. Most likely this is because it replays each forward pass as a recorded CUDA graph, so a short request isn't held up by launching hundreds of GPU kernels one by one.

To see how it holds up under load, 460 validation requests are sent at each level, with at most that many requests waiting for an answer at once:

| Requests at once | Latency (p50) | Latency (p95) | Requests per second |
|---|---|---|---|
| 1 | 12 ms | 14 ms | 80 |
| 2 | 19 ms | 21 ms | 104 |
| 4 | 21 ms | 22 ms | 189 |
| 8 | 32 ms | 40 ms | 217 |
| 16 | 61 ms | 141 ms | 211 |
| 32 | 139 ms | 436 ms | 169 |
| 64 | 268 ms | 903 ms | 173 |

Throughput peaks at about 217 requests per second with 8 at once. Past that, extra requests only wait in line: p95 latency grows from 40 ms at 8 to 903 ms at 64. The load test runs on the same machine as the server and shares its CPUs, so part of that limit may be the test itself.

![p95 request latency against concurrent requests](results/figures/serving_latency.png)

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
