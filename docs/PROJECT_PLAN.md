# lyrics-embedding: project plan

This project finetunes an open embedding model so that a request in plain words finds the right songs by their lyrics. It covers the whole path:

- training in PyTorch on Kaggle's free GPU
- evaluation
- quantization
- benchmarking
- serving with vLLM

The main idea: **five stages, one file per stage, and one config file per run.** Kaggle runs the same code that you test on your Mac.

## Project structure

```
lyrics-embedding/
├── README.md
├── AGENTS.md
├── CLAUDE.md
├── pyproject.toml
├── uv.lock
├── .python-version
├── .env.example
├── .gitignore
│
├── configs/
│   ├── smoke.yaml
│   ├── 0_baseline_lyric.yaml
│   ├── 0_baseline_lyric+summary.yaml
│   ├── 1_inbatch_lyric.yaml
│   ├── 2_inbatch+graded_lyric.yaml
│   ├── 3_inbatch_lyric+summary.yaml
│   └── 4_inbatch+graded_lyric+summary.yaml
│
├── data/
│   ├── combined.jsonl
│   ├── pairs.jsonl
│   ├── manifest.json
│   ├── dataset.json
│   └── DATASET_PROMPT.md
│
├── docs/
│   └── PROJECT_PLAN.md
│
├── lyrics_embedding/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── quantize.py
│   ├── benchmark.py
│   └── report.py
│
├── kaggle/
│   ├── kernel-metadata.json
│   ├── run_template.py
│   ├── push.sh
│   └── pull.sh
│
├── serving/
│   ├── pyproject.toml
│   ├── uv.lock
│   ├── .python-version
│   ├── __init__.py
│   ├── serve.sh
│   ├── client.py
│   └── load_test.py
│
├── tests/
├── outputs/
└── results/
    ├── <run>/
    └── figures/
```

## How a run flows

```
Mac: write code, run smoke.yaml, run tests
        │ git push
        ▼
GitHub ──git clone──► Kaggle run (T4 GPU) ◄── data/ as a private Kaggle Dataset
                          │ train → evaluate → quantize → benchmark
                          ▼
            kaggle/pull.sh → outputs/ (models) + results/ (numbers)
                          │
              ┌───────────┴───────────┐
              ▼                       ▼
   report.py → results/figures/   serving/ → vLLM
```

## What each folder is for

### Root files

- **README.md**: says what the project does, shows how to run each stage, and holds the latest results table and charts.
- **AGENTS.md**: the code style rules and the checks to run before a commit. **CLAUDE.md** only imports it, so Claude Code follows the same rules.
- **pyproject.toml** and **uv.lock**: the dependencies for training, evaluation, quantization and the charts, locked to exact versions. `.python-version` pins Python 3.14. Run everything with `uv run`. vLLM is not here: it has its own environment in [serving/](#serving).
- **.env.example**: placeholders for the values that change from one machine to another. The real `.env` is git-ignored.
  - `DATA_DIR`: where `combined.jsonl` and `pairs.jsonl` are
  - `OUTPUT_DIR`: where models go
  - `RESULTS_DIR`: where numbers go
  - `ENCODE_BATCH_SIZE`: how many texts to encode at once. It depends on the machine's memory, not on the run: 2 fits an 8 GB Mac.
  - `HF_TOKEN`: only needed for gated models
  - `KAGGLE_USERNAME` and `KAGGLE_ENCODE_BATCH_SIZE`: read only by the [kaggle/](#kaggle) scripts, for the kernel ids and the T4's `ENCODE_BATCH_SIZE`
- **.gitignore**: ignores `data/`, `outputs/`, `.env` and `kaggle/build/`, plus `.venv/` and the tool caches.

### configs/

There is one YAML file per experiment. Every tunable value lives here, and the code never hard-codes them: the song text to use, the model name, the text prefixes, the maximum text lengths, the LoRA rank and layers, the learning rate, the batch size, the loss temperatures and weights, and the k values.

- **smoke.yaml**: the real model, 4 songs, one epoch, short text limits and bf16. It trains on an 8 GB Mac in about a minute and catches bugs before you spend GPU hours. Because it uses the same model as the real runs, it tests the same code.
- **0_baseline_lyric.yaml**: the base model with no training. Its score is the baseline that every later run must beat.
- **0_baseline_lyric+summary.yaml**: the same, with `document_text: both`.
- **1_inbatch_lyric.yaml**: the first real experiment, with the in-batch loss only.
- **2_inbatch+graded_lyric.yaml**: the same, with the graded loss from `pairs.jsonl` added.
- **3_inbatch_lyric+summary.yaml** and **4_inbatch+graded_lyric+summary.yaml**: runs 1 and 2 with `document_text: both`.

Each run is named `<number>_<training>_<song text>`, so its name says what it changed. The training part names the loss, not LoRA, because every trained run stores its changes as a LoRA.

The `name` field sets the run's folders: `outputs/<name>/` and `results/<name>/`. Runs never overwrite each other.

```yaml
name: 1_inbatch_lyric
data:
  document_text: lyric
  use_variants: true
  max_examples: null
model:
  base: google/embeddinggemma-2
  query_prefix: "task: search result | query: "
  document_prefix: "title: none | text: "
  query_max_length: 48
  document_max_length: 1088
  dtype: float32
lora:
  r: 16
  alpha: 32
  layers: all
  modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
train:
  epochs: 3
  batch_size: 16
  lr: 2.0e-4
  temperature: 0.05
  checkpoint_every_steps: 56
  seed: 0
pairs:
  weight: 0.0
  target_temperature: 0.15
  score_weights: {semantic: 1.0, emotional: 1.0, thematic: 1.0}
eval:
  max_k: 30
quantize:
  model_variants: [fp32, fp16, int8]
  vector_formats: [fp32, int8, binary]
serve: null
```

`dtype` and the two `quantize` lists are explained in [Number formats](#number-formats). The two prefixes and the `serve` section are explained in [serving/](#serving). `train.temperature` and the `pairs` section are explained in [The two losses](#the-two-losses).

- `data.document_text` picks the song text: `lyric`, `summary` or `both`. With `both`, each song is encoded twice, once from its lyric and once from its summary, and the song's vector is the sum of the two, normalized. pop-can's experiment 5 found this raised hit@15 for its Cantonese songs from 73.5 to 84.1 with no training, because lyrics alone gave weak song vectors. Every song with a request here has Chinese lyrics, so the result should carry over. This project also trains the song side, which may close that gap: score the baseline and the in-batch run both ways, and keep `both` only if it still wins after training.
- `data.use_variants` adds the 300 rewritten requests to the training requests.
- `data.max_examples` caps the number of examples. Only `smoke.yaml` sets it; every other run sets `null`.
- A run that doesn't train, such as `0_baseline_lyric.yaml`, sets `lora`, `train` and `pairs` to `null`.
- A run that isn't quantized and benchmarked sets `quantize` to `null`. Only the served model, `3_inbatch_lyric+summary`, and `smoke` keep it. A benchmark adds 2–3 hours to a Kaggle run, and speed, memory and size are the same for every run, because they share one architecture.
- A run that isn't served sets `serve` to `null`. Only `3_inbatch_lyric+summary` and `smoke` keep it, and `smoke` only for the tests.
- Requests and songs have separate length limits, because a request is a short line and a lyric can run to 1,340 characters. Measured with the real tokenizer, prefix included, requests reach 43 tokens and lyrics 1,066, so real runs set 48 and 1,088 and cut nothing.
- `eval.max_k` is 30. pop-can's decider judges the top 30 songs it retrieves, so hit@30 says whether the right song reaches it. hit@15, which pop-can's LoRA experiments report, is on the same curve. MRR and nDCG use the whole ranking, so they need no k.
- `lora.layers` sets which layers get LoRA: `all`, or a number counted from the top. pop-can's earlier runs trained only the top 8 of 24.
- `lora.modules` names the modules in each chosen layer that get LoRA: the attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) and the MLP (`gate_proj`, `up_proj`, `down_proj`). Only the text model gets LoRA, even though the vision and audio parts have modules with the same names.

### data/

This folder is git-ignored. It is uploaded to Kaggle as a private Dataset: use `kaggle datasets create` the first time and `kaggle datasets version` after that.

The data was built in the pop-can project (`lora/dataset/`). Two files hold everything training and evaluation need. The code reads them directly, so there is no processed copy:

- **combined.jsonl**: one row per song, 3,549 rows. This is the whole catalog that pop-can's app searches.
  - `song_id`, `title`, `artist`, `summary`, `lyric`
  - `split`: `training` (582), `validation` (460), `test` (400) or `corpus` (2,107). Corpus songs are only searched, never trained or scored on.
  - `request`: one playlist request for the song, as a `theme`, two `mood` words and a `scenario`. `data.py` joins them into one line, such as `受咗傷都要跑完比賽 熱血 堅持 練跑前熱身`. Corpus rows have none.
  - `variants`: 300 rewritten training requests in three styles (slang, short, sentence). Each is an extra request for the same song.
  - `mood`, `mood2`, `topic`: label codes, for breaking scores down by mood and topic.
- **pairs.jsonl**: 800 song pairs scored by hand, for the graded loss. 200 anchor songs have 4 candidates each (2 near, 1 middle, 1 random): 600 pairs in `training` and 200 in `validation`. Each pair has three scores from 0 to 1: `semantic`, `emotional` and `thematic`. Songs are given by `song_id`, and their text is in `combined.jsonl`.
- **manifest.json**, **dataset.json** and **DATASET_PROMPT.md**: how pop-can built the dataset. The code doesn't read them.

Where the song text came from:

- `lyric`: pop-can's `curated.songs` table, as exported to `lora/data/embed/out/lyrics.json` on 2026-12-14. The test requests were written from these lyrics.
- `summary`: pop-can's `song_summaries.json`. The pairs were scored from these summaries.

What was checked:

- Every song has a lyric and a summary. The shortest lyrics belong to short songs (24 characters at the least); none are missing.
- In the 1,442 songs with requests, lyrics run from 97 to 1,340 characters, with a median of 376. Summaries are about 110.
- No test or validation song shares its lyric with any other song. There are 83 near-duplicate pairs, such as remixes and second versions, but each is between two corpus songs or between a training song and a corpus song, so none affects a score.
- Pairs never mix splits, and no test song is in any pair.

### docs/

Plans and decisions, including this file.

### lyrics_embedding/

This is the Python package. Its name is the root folder's name with an underscore, because Python imports can't contain dashes. Each stage is a module, and every stage runs the same way from the repo root. `uv run` installs the locked dependencies on first use; the package itself is never installed:

```bash
uv run python -m lyrics_embedding.train --config configs/1_inbatch_lyric.yaml
```

| File | Stage | Reads | Writes |
|---|---|---|---|
| `config.py` | — | a YAML file + `.env` | a typed settings object |
| `data.py` | — | `data/combined.jsonl`, `data/pairs.jsonl` | nothing: helpers that return each split's requests, songs and pairs, with the prefixes added |
| `model.py` | — | — | helpers: load the base model, add LoRA, merge LoRA, save |
| `train.py` | 1 | the training split of both files, and the validation split to pick the checkpoint | checkpoints and the merged model in `outputs/<run>/`, `results/<run>/train_log.csv` |
| `evaluate.py` | 2 | a model, the validation requests (test only in the final run) and all 3,549 songs | `results/<run>/metrics.json` (hit@k for k = 1–30, MRR, nDCG) |
| `quantize.py` | 3 | the merged model | the three model variants (see [Number formats](#number-formats)) in `outputs/<run>/` |
| `benchmark.py` | 4 | each variant | `results/<run>/benchmark.json` (speed, memory, size and quality per variant) |
| `report.py` | 5 | everything in `results/` | charts in `results/figures/` |

Rules:

- **`train.py` is a plain PyTorch loop with two loss terms,** explained in [The two losses](#the-two-losses). The `peft` library adds LoRA. It saves a checkpoint every `checkpoint_every_steps` steps and after the last step, so a Kaggle run that ends early doesn't lose the work. Set it below the run's total steps, or the last step is the only checkpoint. The checkpoint with the lowest validation loss is the one merged.
- **Every decision uses the validation split:** choosing the checkpoint, comparing runs, and `benchmark.py`. `evaluate.py` scores the validation split unless it's given `--split test`. The test split is scored once, for the final model, at the very end.
- **`evaluate.py` and `benchmark.py` write numbers only, never charts.**
- **`benchmark.py` runs every variant through the same evaluation code as `evaluate.py`,** so quantization's quality loss is measured, not guessed.
- **`benchmark.py` also checks every variant's vectors for NaN and compares them with the fp32 vectors.** This catches the overflow problem.

#### The two losses

One script does all the training. EmbeddingGemma is a single model: requests and songs go through the same weights, and only the prefix differs. So training the song side doesn't need a second model or a second script: gradients flow through the song encoding as well as the request encoding.

Both losses work the same way. They build a table of cosine similarities, multiply it by 20 (1 / `train.temperature`), and take cross-entropy against target probabilities for each row. Only the targets differ, so one function computes both.

1. **In-batch contrastive loss**, from `combined.jsonl`. Take 16 requests and their 16 songs and build a 16×16 table. Each row is a 16-way choice, and the target is 100% on the request's own song, so the loss is lowest when the true pair has the highest similarity in its row. The other 15 songs act as wrong answers. The training requests are the 582 originals plus the 300 variants. When a request and its variant land in the same batch, their song is in the table twice. Both copies are right, so the target is split between them.
2. **Graded loss**, from `pairs.jsonl`. This is a soft-label cross-entropy, a form of KL-divergence distillation. Each anchor song is compared with its 4 candidates, and the target is spread out instead of being 100% on one song. The three scores are combined with `pairs.score_weights`, divided by `pairs.target_temperature` (0.15) and passed through softmax: scores of 1.0 / 0.75 / 0.1 become about 84% / 16% / 0%. The model is pushed to put its own probabilities in the same shape. Both texts in a pair are songs, so this loss trains the song side directly.

The total loss is `in-batch + pairs.weight × graded`. `1_inbatch_lyric` sets `pairs.weight: 0` and trains on the in-batch loss alone, and `2_inbatch+graded_lyric` adds the graded loss. The validation score decides whether it helps.

Training full lyrics with gradients costs GPU memory: 16 lyrics of up to 852 tokens each (the longest training lyric), in fp32. Turn on gradient checkpointing, and use the smoke run to find the largest batch that fits on the T4.

### kaggle/

This folder runs the stages on Kaggle's free GPU from your terminal, with the Kaggle CLI. There are no notebooks.

- **kernel-metadata.json**: tells Kaggle to:
  - run `run.py` as a script
  - use a T4 GPU, with internet on
  - attach the data Dataset
- **run_template.py**: the script Kaggle runs.
  1. It clones the repo at an exact commit into `/tmp/repo`. That is outside `/kaggle/working/`, so the repo and its packages aren't saved as output.
  2. It installs uv and runs `uv sync --frozen`. This downloads Python 3.14 and the exact packages in `uv.lock`, instead of using the ones Kaggle preinstalls, so the run matches your Mac. It stops if `torch.cuda.is_available()` is false.
  3. It runs train → evaluate → quantize → benchmark for one config, scoring the validation split. Quantize and benchmark skip a config whose `quantize` is `null`.
  4. It writes into `/kaggle/working/`, using the same `outputs/` and `results/` layout as the repo.
  5. In serve mode, it skips steps 3 and 4. It links the attached kernel's `merged/` folder as the run's merged model, then serves it and runs `client.py` and `load_test.py` (see [serving/](#serving)). Only `results/<run>/serving.json` is saved.
  6. In test mode, it also skips steps 3 and 4. It links the attached kernel's `merged/` folder the same way, then runs `evaluate.py --split test`. Only `results/<run>/metrics_test.json` is saved.
- **push.sh `<run>` [test|serve [`<kernel>`]]**: writes the config name and the current git commit into `run_template.py`, saves the result as `kaggle/build/run.py`, and pushes it. A pushed script can't take command-line arguments, which is why this step exists. Commit and push to GitHub first: it stops if you haven't.
  - Each config gets its own kernel, such as `lyrics-embedding-1-inbatch-lyric`. Kaggle ids hold only letters, numbers and hyphens, so each `_` and `+` becomes `-`. `kaggle kernels output` only downloads a kernel's latest version, so with one shared kernel, pushing run 2 would hide run 1's files.
  - `test` and `serve` each push a separate kernel, `<kernel id>-test` or `<kernel id>-serve`, and attach the output of the training kernel `<kernel>` with `kernel_sources`. `<kernel>` defaults to the run's own training kernel. Runs trained before the rename need their old kernel name, such as `lyrics-embedding-exp03-both` for `3_inbatch_lyric+summary`.
- **pull.sh `<run>` [serve]**: downloads the finished run's files and replaces `outputs/<run>/` and `results/<run>/` with them. The Kaggle log stays in `kaggle/build/output/<run>/`.
  - `serve` downloads the run's serve kernel instead, and copies only its `serving.json` into `results/<run>/`. The training run's `metrics.json` and `benchmark.json` stay. Its log stays in `kaggle/build/output/<run>-serve/`.

```json
{
  "id": "<user>/<slug>",
  "title": "<slug>",
  "code_file": "run.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": "true",
  "enable_gpu": "true",
  "enable_internet": "true",
  "machine_shape": "NvidiaTeslaT4",
  "dataset_sources": ["<user>/lyrics-embedding-data"],
  "kernel_sources": []
}
```

A full run is three commands:

```bash
kaggle/push.sh 1_inbatch_lyric                                        # start the GPU run
uv run kaggle kernels status <user>/lyrics-embedding-1-inbatch-lyric  # running, finished or failed
kaggle/pull.sh 1_inbatch_lyric                                        # bring the results home
```

A serving run is the same three commands with `serve`:

```bash
kaggle/push.sh 3_inbatch_lyric+summary serve lyrics-embedding-exp03-both
uv run kaggle kernels status <user>/lyrics-embedding-3-inbatch-lyric-summary-serve
kaggle/pull.sh 3_inbatch_lyric+summary serve                         # bring serving.json home
```

Kaggle notes:

- **Log in once with `uv run kaggle auth login`.** Kaggle CLI 2 no longer reads `KAGGLE_USERNAME` and `KAGGLE_KEY`.

- **Use the T4, not the P100.** vLLM needs compute capability 7.0 or higher, and the P100 is 6.0. `machine_shape` sets the T4 explicitly.
- **The free tier has limits.** You get about 30 GPU hours a week, and one run can last about 12 hours.
- **Each run installs its own packages.** Kaggle's preinstalled Python and packages won't match `uv.lock`, so `run_template.py` runs `uv sync --frozen`. Downloading torch and its CUDA libraries adds a few minutes to each run. The locked torch is built for CUDA 13, which still supports the T4. The first run should check that `torch.cuda.is_available()` is true.
- **You can only add secrets by hand, in Kaggle's web editor.** To need none:
  - Keep the repo public, so `git clone` needs no token.
  - `google/embeddinggemma-2` isn't gated on Hugging Face, so it needs no token.
  - The older `google/embeddinggemma-300m` is gated. Either add `HF_TOKEN` once in the web UI, or attach the Kaggle Models copy with `model_sources` and load it from `/kaggle/input/`.
- **Train in fp32 on the T4.** [Number formats](#number-formats) explains why.

### serving/

This folder serves the finetuned model through vLLM's OpenAI-compatible `/v1/embeddings` endpoint.

**vLLM has its own environment.** `serving/` is a separate uv project with its own `pyproject.toml` and `uv.lock`. vLLM pins an exact torch version (vLLM 0.35 pins torch 2.14), so keeping it out of the main lockfile lets training use a newer torch. The two never need to share an environment: the vLLM server is a separate process and doesn't import this project's code. The serving lockfile resolves for Linux x86_64 only, so `uv sync` in `serving/` stops with an error on the Mac.

- **serve.sh `<run>` [vLLM options]**: runs vLLM from the serving environment, and passes any extra options on to it. Stop it with Ctrl+C.

  ```bash
  uv run --frozen --project serving vllm serve $OUTPUT_DIR/<run>/merged \
    --served-model-name <run> --runner pooling --dtype float16 \
    --limit-mm-per-prompt '{"image": 0, "audio": 0, "video": 0}'
  ```

  - `--dtype float16` because vLLM can't run this model in fp32 on a T4. Its Triton attention kernel needs 66,560 bytes of shared memory for the 512-wide heads in fp32, and the T4 has 65,536. fp16 halves that, and the T4 has no bf16. The overflow problem doesn't show up: the benchmark found no NaN and the same MRR in fp16, and `client.py` still checks every served vector against the fp32 model.
  - `--limit-mm-per-prompt` skips the vision and audio parts, which lyrics don't need. vLLM then loads only the 271M-number text model, which saves up to 64% of GPU memory. vLLM 0.35 reads it as JSON; the older `image=0,...` form fails.
  - `--served-model-name` makes the run's name the `model` that requests ask for.
- **client.py**: `uv run python -m serving.client --config configs/<run>.yaml` checks that the server's vectors match the ones `evaluate.py` makes. It runs in the main environment and needs `SERVER_URL` in `.env`.
  - It sends the first `serve.num_examples` validation requests and their songs, with the config's prefixes. With `document_text: both`, it sends each song's lyric and summary and adds the two vectors, as `evaluate.py` does. This catches tokenizer, prefix, pooling or normalization mismatches.
  - Each request asks vLLM to cut texts at the config's max lengths from the end, as sentence-transformers does (`truncation_side: right`). Real runs set limits that cut nothing.
  - It encodes the same texts with the merged model, as `evaluate.py` does. It fails on any NaN vector, or when a cosine similarity is below `serve.min_cosine`. `serve.timeout` is how long one request may take.
  - It sends `ENCODE_BATCH_SIZE` texts in each request, so a long list of songs doesn't become one huge request.
- **load_test.py**: `uv run python -m serving.load_test --config configs/<run>.yaml` measures the server's quality and speed, and writes `results/<run>/serving.json`. It runs in the main environment and needs `SERVER_URL` in `.env`.
  - First, it scores the server on the whole validation split with the `evaluate.py` code: every song and every request is encoded by the server. It counts the song and request vectors that hold a NaN. This also warms the server up.
  - Then, for each of `serve.concurrency_levels` (1, 2, 4, … 64), it sends `serve.requests_per_level` validation requests (460, each once), one request per POST, as search queries arrive. At most that many wait for an answer at once.
  - Latency is timed from when a request is sent to its answer. Time spent waiting for a free slot isn't counted, so it shows the server's own queue. Requests per second is the level's requests divided by its total time.
  - `serving.json` holds the config, the git commit, `nan_vectors`, `metrics` (hit@k, MRR and nDCG), and for each level `request_ms` (p50 and p95) and `requests_per_second`.
  - The latency includes HTTP on localhost, which `benchmark.py`'s in-process timing doesn't.

What vLLM's support for EmbeddingGemma 2 means for this project:

- **vLLM supports it from version 0.32**, as the `EmbeddingGemma2Model` architecture. The serving lockfile pins 0.35. vLLM does the mean pooling and the L2 normalization inside the model code.
- **vLLM can't serve LoRA adapters for this model yet.** That support is still an open pull request. So serving the merged model, with the LoRA folded into the base by `model.py`, is required, not just simpler.
- **`model.py` must save the merged model in the same format as `google/embeddinggemma-2`:** the same config, the same weight names, and the vision and audio parts still included. vLLM then loads it exactly like the original, and `--limit-mm-per-prompt` skips the unused parts at load time. The merged folder has no `preprocessor_config.json` or `tokenizer.model`, because transformers 5.27 writes their contents to `processor_config.json` and `tokenizer.json`. transformers 5.25.1, which vLLM 0.35 locks, loads the config, tokenizer and processor from those files, so nothing needs copying from the base model.
- **The model expects a text prefix, and vLLM doesn't add it.** EmbeddingGemma 2 was trained with a short prefix on every text: `task: search result | query: ` before a query, and `title: <title> | text: ` before a document, with `none` when there is no title. The client must send them. Training, `evaluate.py` and `client.py` must use the same prefixes, which is why they live in the config. Putting the song's title in place of `none` is an experiment worth trying.
- **vLLM tested this model on an A100 and an H200, not a T4.** The first serving run on Kaggle found that fp32 doesn't fit on the T4, so it serves fp16.

What the T4 run found, compared with `benchmark.py`'s transformers numbers on the same GPU:

- **Quality held.** vLLM in fp16 scores MRR 0.490 on the validation split, with no NaN vectors. That matches transformers in fp16 (0.490) and fp32 (0.489).
- **One request is 4 times faster.** vLLM's p50 is 12 ms with one request at a time, HTTP included. transformers takes 48 ms in fp32 and 56 ms in fp16. For a request of a few dozen tokens, the time goes to launching GPU kernels, not to the math. Most likely vLLM saves it by replaying each forward pass as a recorded CUDA graph.
- **Throughput peaks at about 217 requests per second with 8 at once.** Past that, requests only queue: p95 grows from 40 ms at 8 to 141 ms at 16 and 903 ms at 64. The load test shares the machine's CPUs with the server, so part of that limit may be the test itself.

vLLM needs an NVIDIA GPU, so it won't run on the Mac. Test it on Kaggle with `kaggle/push.sh <run> serve`, which serves a model trained by an earlier run, without training it again (see [kaggle/](#kaggle)). The run syncs the serving environment and starts `serve.sh` in the background. It waits for `/health`, runs `client.py` and then `load_test.py` against localhost, then stops the server, even if a step fails. vLLM gets half the T4's memory (`--gpu-memory-utilization 0.5`), so the reference model in `client.py` fits beside it. If vLLM gives trouble, Hugging Face's Text Embeddings Inference is an alternative built only for embeddings.

### tests/

Fast CPU tests, run with `pytest` before every push:

- the metric math (hit@k on a hand-made example)
- the data file format
- one training step on a tiny model

### outputs/

This folder is git-ignored and holds the big files: checkpoints, the merged model and the quantized variants. There is one folder per run: `outputs/<run>/`.

### results/

This folder is committed. It holds small files only, which makes it the history of every experiment.

- `results/<run>/metrics.json`: the config, the git commit, the split that was scored and the quality metrics.
- `results/<run>/benchmark.json`: speed, memory, size and quality for each variant.
- `results/<run>/train_log.csv`: training and validation loss per step.
- `results/<run>/serving.json`: the served model's validation quality and NaN count, and its latency and requests per second at each concurrency level.
- `results/figures/`: the charts from `report.py`.

## Number formats

### What a format is

A model is a very large list of numbers, called its weights. The format says how many bits each number uses. Fewer bits make the model smaller and faster, but every number is rounded more.

| Format | Bytes per number | 100M numbers take | Precision | Largest number | Notes |
|---|---|---|---|---|---|
| fp32 | 4 | 400 MB | ~7 digits | ~3.4 × 10³⁸ | The safe default. Slowest and biggest. |
| bf16 | 2 | 200 MB | ~2–3 digits | ~3.4 × 10³⁸ | Same range as fp32, rougher rounding. The T4 has no native support for it. |
| fp16 | 2 | 200 MB | ~3–4 digits | **65,504** | Fast on the T4, but the small range causes the overflow problem. |
| int8 | 1 | 100 MB | 256 allowed values per group, plus a scale | set by the scale | Only for running a model, not training it. Fast on CPUs. |

Skip int4 and fp8. int4 loses too much on a model this small, and fp8 needs a newer GPU than the T4.

### The formats EmbeddingGemma ships in

| Model | Stored as | Numbers | File size | Gated on Hugging Face |
|---|---|---|---|---|
| `google/embeddinggemma-300m` | fp32 | 303M | 1.2 GB | Yes, needs `HF_TOKEN` |
| `google/embeddinggemma-2` | bf16 | 744M: text 271M, audio 305M, vision 167M | 1.5 GB | No |

- **Google publishes EmbeddingGemma 2 only in bf16, but this project loads it as fp32** (`model.dtype: float32`). The conversion is exact, so there's no need to look for an fp32 copy.
- **"Stored as" is only how the file saves the weights.** You choose the format the model runs in when you load it, with `model.dtype` in the config.
- **Loading bf16 weights as fp32 loses nothing.** A bf16 number is an fp32 number with its last 16 bits cut off, so turning it back into fp32 is exact. It only uses twice the memory.
- **Going the other way rounds every number:** fp32 to bf16, fp16 or int8.
- **Lyrics only need the text part of EmbeddingGemma 2.** The audio and vision parts still take memory if the library loads them.
- **Google says to run EmbeddingGemma in fp32 or bf16, never fp16.** The EmbeddingGemma 2 model card explains why: its "activation range exceeds the dynamic range of float16", and in fp16 it "returns NaN or silently degraded embeddings rather than raising an error".

### The overflow problem

Every format has a largest number it can hold. For fp16 that number is 65,504.

While the model runs, it computes many in-between numbers, called activations. They are the results of multiplying and adding the weights, layer by layer. The weights themselves are small, but in Gemma models some activations grow past 65,504.

Here is what happens in fp16:

1. A number past 65,504 becomes `inf` (infinity).
2. A later step computes something like `inf − inf`, which gives `NaN` ("not a number").
3. Anything computed from a `NaN` is also `NaN`, so it spreads. Within a few layers the whole output vector can be `NaN`.

Think of a calculator whose screen can only show numbers up to 65,504. A bigger result shows "Error", and every sum that uses that Error also shows Error.

**The dangerous part is that nothing raises an error.** There are two ways it can go:

- The vectors come out as `NaN`, and search returns nonsense.
- Only some values break. The vectors are then quietly worse, and hit@k drops with no visible cause.

bf16 doesn't have this problem. It has the same range as fp32 and only rounds more roughly. That's why Google says bf16 or fp32.

How this project catches it:

- `benchmark.py` checks every variant's vectors for `NaN` and compares them with the fp32 vectors. Their cosine similarity should be close to 1.
- `client.py` runs the same check on the served model.

Underflow is the opposite problem: tiny numbers round to 0. It matters when training in fp16, because small gradients become 0, and a technique called loss scaling fixes it. This project trains in fp32, so it doesn't come up.

### Which format in each part

| Part | Format | Why |
|---|---|---|
| Smoke test on the Mac | bf16 | In fp32 the model takes 3 GB, and an 8 GB Mac swaps: one training step took over a minute. In bf16 it takes 3.5 seconds. |
| Training on the Kaggle T4 | fp32 | EmbeddingGemma breaks in fp16, and the T4 has no native bf16. On a GPU with bf16 (A100, L4, H100), bf16 would be the choice. |
| LoRA adapter weights | fp32 | They're tiny, so a smaller format saves nothing, and fp32 keeps training stable. |
| `evaluate.py` | fp32 | This is the reference score. Every other variant is compared against it. |
| `quantize.py` | fp32, fp16, int8 | The three model variants below. |
| `benchmark.py` | each variant on the hardware it's meant for | fp32 and fp16 on the T4, int8 on the CPU. |
| Serving with vLLM on the T4 | fp16 (`--dtype float16`) | vLLM's attention runs out of shared memory in fp32 on the T4. `client.py` checks the vectors against fp32. |
| Stored song vectors | fp32, plus int8 and binary in the benchmark | Shows how much index size you save and how much hit@k you lose. |

Set `model.dtype` in the config. Don't choose the format with `torch.cuda.is_bf16_supported()`: on recent PyTorch it can say yes on a T4, because PyTorch can emulate bf16 there, slowly.

### The three model variants

`quantize.py` makes exactly three model variants:

- **fp32 in PyTorch**
- **fp16 in PyTorch on the GPU**
- **int8 in ONNX Runtime on the CPU**

What each one is for:

- **fp32 in PyTorch** is the reference. Every other variant is measured against it.
- **fp16 in PyTorch on the GPU** tests whether a model half the size runs faster on the T4.
  - Expect EmbeddingGemma to break here, because of the overflow problem. The benchmark records that as evidence: the `NaN` count and the similarity to fp32.
  - Models that do work in fp16, such as multilingual-e5 or bge-m3, get about a 2× speedup.
- **int8 in ONNX Runtime on the CPU** tests whether a model a quarter of the size is fast enough to serve without a GPU. int8 stores a scale for each group of numbers, so large values don't overflow the way they do in fp16. It loses some precision instead.

ONNX is a file format, not a number format. It lets the model run outside PyTorch, in ONNX Runtime, which is fast on CPUs.

### Song vector formats

This is separate from the model. Every song gets one vector, stored for search, and each vector holds hundreds of numbers. In the benchmark, the vectors are stored three ways:

| Format | Size per number | Compared with fp32 |
|---|---|---|
| fp32 | 4 bytes | the reference |
| int8 | 1 byte | 4× smaller |
| binary | 1 bit | 32× smaller |

The benchmark shows how much hit@k each format loses. With a few thousand songs, the whole index is a few MB in any format, so this is a learning exercise here, not a real need.

### What benchmark.py records

`results/<run>/benchmark.json` has three parts, all on the validation split.

- `model_variants`: for each variant:
  - `device`: where it ran. fp32 and fp16 run on the GPU, and int8 on the CPU.
  - `size_mb`: the variant's folder on disk. The fp32 and fp16 folders also hold the vision and audio parts, but the int8 file holds only the text model. So int8 looks smaller than its 4× saving alone.
  - `memory_mb`: the peak CUDA memory on the GPU, and the growth of the process's memory (RSS) on the CPU. It is `null` on the Mac's MPS, which has no peak to read.
  - `songs_per_second`: how fast it encodes all songs at `ENCODE_BATCH_SIZE`. This is the speed of building the index.
  - `request_ms`: p50 and p95 of the time to encode one request on its own, the way a search query arrives. Latency under load is measured when serving.
  - `metrics`: hit@k, MRR and nDCG, from the same code as `evaluate.py`.
- `compared_with_fp32`: for each variant, how many song and request vectors hold a `NaN`, and the mean and lowest cosine similarity to the fp32 vectors. A request whose song scores `NaN` ranks last, so broken vectors can't score well by accident.
- `vector_formats`: the fp32 model's song vectors stored as fp32, int8 (one scale for every number) and binary (the sign of each number), with the index size in bytes and the metrics. Requests stay fp32, because they're encoded for each search and never stored.

### Three rules

1. **Train and evaluate in fp32** unless both the GPU and the model support something smaller.
2. **Shrink only for serving,** and keep a smaller variant only if the benchmark shows the quality held.
3. **Always compare against fp32.** It's the ground truth for every other variant.

## report.py and the charts

`report.py` reads every `results/<run>/` folder and draws charts with matplotlib into `results/figures/`. It runs on the Mac in seconds. Drawing is kept apart from evaluating and benchmarking for three reasons:

- The useful charts compare runs, and one evaluate run only knows about itself.
- You can redraw or restyle a chart without spending Kaggle GPU hours.
- The README can show the latest charts straight from `results/figures/`.

Four charts worth having:

1. Training and validation loss over steps: did it learn, and when does it start to overfit?
   - Data: `train_log.csv`. File: `figures/loss.png`.
2. hit@k for k = 1–30, one line per model.
   - Data: `metrics.json`. File: `figures/hit_at_k.png`.
3. Quality vs latency, one point per quantized variant. This is the quantization tradeoff in one picture.
   - Validation MRR against p50 request latency. MRR needs no k to be picked.
   - Data: `benchmark.json`. File: `figures/quality_vs_latency.png`.
4. Serving: p95 latency as concurrent requests increase, one line per served run. The concurrency axis doubles at each step.
   - Data: `serving.json`. File: `figures/serving_latency.png`.

## Build order

1. **`data.py` + `evaluate.py`.** Score `0_baseline_lyric.yaml` on the validation split. That score is the baseline.
2. **`train.py`.** Get `smoke.yaml` running on the Mac, then run `1_inbatch_lyric.yaml` and `2_inbatch+graded_lyric.yaml` on Kaggle.
3. **`report.py`.** Draw the loss chart and the hit@k chart as soon as there are two runs.
4. **`quantize.py` + `benchmark.py`.** Then add the quality-vs-latency chart.
5. **`serving/`.** Then add the serving-latency chart.
6. **The final test.** Pick the best run by its validation score and score it on the test split, once. Change nothing after seeing that number.
