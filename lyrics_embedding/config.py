"""Load a run's YAML config and the machine's `.env` into one typed object."""

from pathlib import Path
from typing import Literal

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, SecretStr

type Dtype = Literal["float32", "bfloat16", "float16"]
type Variant = Literal["fp32", "fp16", "int8"]
type VectorFormat = Literal["fp32", "int8", "binary"]


class _Section(BaseModel):
    """Base for YAML sections: unknown keys and wrong types are errors."""

    model_config = ConfigDict(extra="forbid", strict=True)


class DataSettings(_Section):
    """Which song text and requests to use."""

    document_text: Literal["lyric", "summary", "both"]
    use_variants: bool
    max_examples: int | None


class ModelSettings(_Section):
    """The base model, its text prefixes and length limits."""

    base: str
    query_prefix: str
    document_prefix: str
    query_max_length: int
    document_max_length: int
    dtype: Dtype


class LoraSettings(_Section):
    """The LoRA adapter's shape and the text-model modules it goes on."""

    r: int
    alpha: int
    layers: Literal["all"] | int
    modules: list[str]


class TrainSettings(_Section):
    """The training loop and the in-batch loss."""

    epochs: int
    batch_size: int
    lr: float
    temperature: float
    checkpoint_every_steps: int
    seed: int


class ScoreWeights(_Section):
    """How much each hand-made pair score counts."""

    semantic: float
    emotional: float
    thematic: float


class PairsSettings(_Section):
    """The graded loss from `pairs.jsonl`."""

    weight: float
    target_temperature: float
    score_weights: ScoreWeights


class EvalSettings(_Section):
    """The search metrics."""

    max_k: int


class QuantizeSettings(_Section):
    """The model variants and song vector formats to benchmark."""

    model_variants: list[Variant]
    vector_formats: list[VectorFormat]


class ServeSettings(_Section):
    """The served model's vector check and load test."""

    num_examples: int
    min_cosine: float
    timeout: float
    concurrency_levels: list[int]
    requests_per_level: int


class Settings(BaseModel):
    """One run's settings.

    `lora`, `train` and `pairs` are None for runs that don't train,
    `quantize` is None for runs that aren't quantized and benchmarked, and
    `serve` is None for runs that aren't served.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    data: DataSettings
    model: ModelSettings
    lora: LoraSettings | None
    train: TrainSettings | None
    pairs: PairsSettings | None
    eval: EvalSettings
    quantize: QuantizeSettings | None
    serve: ServeSettings | None
    data_dir: Path
    output_dir: Path
    results_dir: Path
    encode_batch_size: int
    hf_token: SecretStr | None
    server_url: str | None


def load_settings(config_path: Path, env_path: Path | None = None) -> Settings:
    """Load a run's YAML config and `.env` into one validated Settings.

    Args:
        config_path: The run's YAML file, such as `configs/smoke.yaml`.
        env_path: The `.env` file. None lets python-dotenv find the repo's `.env`.

    Returns:
        The validated settings.
    """
    run = yaml.safe_load(config_path.read_text())
    env = dotenv_values(env_path)
    return Settings.model_validate(
        {
            **run,
            "data_dir": env.get("DATA_DIR"),
            "output_dir": env.get("OUTPUT_DIR"),
            "results_dir": env.get("RESULTS_DIR"),
            "encode_batch_size": env.get("ENCODE_BATCH_SIZE"),
            "hf_token": env.get("HF_TOKEN") or None,
            "server_url": env.get("SERVER_URL") or None,
        }
    )


def load_results_dir(env_path: Path | None = None) -> Path:
    """Load `RESULTS_DIR` from `.env`, for tools that read every run, not one.

    Args:
        env_path: The `.env` file. None lets python-dotenv find the repo's `.env`.

    Returns:
        The folder with one subfolder per run.
    """
    results_dir = dotenv_values(env_path).get("RESULTS_DIR")
    if not results_dir:
        raise ValueError("RESULTS_DIR is not set in .env.")
    return Path(results_dir)
