# Embedding Model for Lyrics

A small embedding model, finetuned to find Cantonese songs by the meaning of their lyrics.

## Features

- **Search by meaning:** describe a theme, a mood and a moment, and it finds songs that fit.
- **LoRA finetuning:** trains [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) on Kaggle's free T4 GPU.
- **One config per run:** each run saves its scores, so runs are easy to compare.
- **Quantization:** makes fp32, fp16 and int8 versions, and measures what each one loses.
- **Fast serving:** vLLM answers one request in 12 ms.

## Quick start

You need [uv](https://docs.astral.sh/uv/). The song data is not in the repo, so bring your own in the format under [Data](#data).

1. Copy the settings file, and put `combined.jsonl` and `pairs.jsonl` in `data/`.

   ```bash
   cp .env.example .env
   ```

2. Run the tests. They read the data too.

   ```bash
   uv run pytest
   ```

3. Do a quick test run. It trains on only 4 songs, which takes about a minute on a Mac after the base model is downloaded.

   ```bash
   uv run python -m lyrics_embedding.train --config configs/smoke.yaml
   uv run python -m lyrics_embedding.evaluate --config configs/smoke.yaml
   ```

## Evaluation

Each of the 460 validation requests searches all 3,549 songs. The songs are read as lyric + summary.

| Model | Right song first | In top 10 | In top 30 | MRR |
|---|---|---|---|---|
| Before training | 27.6% | 60.4% | 76.3% | 0.393 |
| After training | 37.8% | 71.3% | 84.6% | 0.489 |

![Share of requests that find the right song, for each run](results/figures/hit_at_k.png)

On 400 test requests, used only once at the end, the right song is in the top 10 for 75.8%. All 6 runs are in [docs/results.md](docs/results.md).

## Benchmarks

### Quantization

| Version | Runs on | Size | MRR | One request |
|---|---|---|---|---|
| fp32 | T4 GPU | 3,010 MB | 0.489 | 48 ms |
| fp16 | T4 GPU | 1,521 MB | 0.490 | 56 ms |
| fp16 with vLLM | T4 GPU | 1,521 MB | 0.490 | 12 ms |
| int8 | CPU | 311 MB | 0.467 | 56 ms |

fp16 is the version to serve. It is half the size of fp32 with the same quality. fp32 does not run with vLLM on a T4.

### Serving under load

460 requests were sent to vLLM, with more and more of them at once.

| Requests at once | Typical wait (p50) | Slow wait (p95) | Requests per second |
|---|---|---|---|
| 1 | 12 ms | 14 ms | 80 |
| 8 | 32 ms | 40 ms | 217 |
| 64 | 268 ms | 903 ms | 173 |

![Slow waits (p95) grow quickly after 8 requests at once](results/figures/serving_latency.png)

The server is fastest with 8 requests at once. After that, requests wait in line. All tables and charts are in [docs/results.md](docs/results.md).

## Train on Kaggle

1. Log in once with `uv run kaggle auth login`, and set `KAGGLE_USERNAME` in `.env`.
2. Upload `data/` as a private Kaggle Dataset named `lyrics-embedding-data`.
3. Push your commit to GitHub, then start a run and bring the results home.

   ```bash
   kaggle/push.sh 1_inbatch_lyric
   kaggle/pull.sh 1_inbatch_lyric
   ```

Every command, from the baseline to the load test, is in [docs/commands.md](docs/commands.md).

## Data

| File | One line is | Main fields |
|---|---|---|
| `combined.jsonl` | A song, with a request that fits it | `song_id`, `split`, `lyric`, `summary`, `request`, `variants` |
| `pairs.jsonl` | Two songs, with scores for how alike they are | `split`, `anchor`, `candidate`, `semantic`, `emotional`, `thematic` |

`split` is `training`, `validation`, `test` or `corpus`.

## Project structure

- `lyrics_embedding/`: training, evaluation, quantization, benchmark and charts.
- `configs/`: one file per run.
- `kaggle/`: scripts that start a GPU run and fetch its results.
- `serving/`: the vLLM server, its check and the load test.
- `results/`: scores and charts of every run.

## Technical details

### Teaching the model what fits

- **Problem:** The base model has not learned which song fits a playlist request.
- **Solution:** Each training step shows 24 requests and their songs. The model learns to match each request with its own song.
- **Good to know:** LoRA trains a small add-on and leaves the base model as it is. This makes training on one free GPU possible.

### Reading between the lines

- **Problem:** Lyrics are poetic, but requests are plain.
- **Solution:** Each song also has a plain summary. The lyric and the summary each become a vector, a list of numbers that stands for meaning. The two are added together.
- **Result:** The right song is in the top 10 for 71.3% of requests. With lyrics alone, it is 58.9%.

### Half the size, same quality

- **Problem:** fp32 is precise but large. It also does not run with vLLM on a T4.
- **Solution:** fp16 stores each number in half the space.
- **Risk:** fp16 cannot hold numbers above 65,504. A bigger number breaks the vector, and no error is shown. So the benchmark checks every vector and compares it with fp32.
- **Result:** No broken vectors, and the same search quality.

### A smaller song index

- **Problem:** Every song needs a stored vector, and they add up.
- **Solution:** The stored vectors can be shrunk too.
- **Result:** int8 cuts the index from 10.9 MB to 2.7 MB with the same quality. Binary cuts it to 0.34 MB, but the MRR drops from 0.489 to 0.467.

### A fair test

- **Problem:** A score looks too good if you tune on the test data.
- **Solution:** Every choice uses the validation requests. The test requests are used once, at the end.
- **Good to know:** A gap under 0.02 MRR counts as no difference. Then the simpler model wins.

The design and the reason for each decision are in [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md).
