"""Load the embedding model, add and merge LoRA, save it, and turn texts into vectors."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray

# onnxruntime ships no type hints.
from onnxruntime import InferenceSession  # type: ignore[import-untyped]
from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from sentence_transformers import SentenceTransformer
from sentence_transformers.base.modules.transformer import Transformer
from transformers import AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from lyrics_embedding.config import Dtype, LoraSettings, Settings


@dataclass(frozen=True)
class OnnxModel:
    """An ONNX model that turns token ids into unit-length vectors, and its tokenizer."""

    session: InferenceSession
    tokenizer: PreTrainedTokenizerBase


def load_model(
    settings: Settings, path: Path | None = None, dtype: Dtype | None = None
) -> SentenceTransformer:
    """Load a model in `model.dtype`, on the GPU or MPS when there is one.

    Args:
        settings: The run's settings.
        path: A saved model's folder, such as a merged model. None loads `model.base`.
        dtype: The format to load the model in, in place of `model.dtype`.

    Returns:
        The model. It mean-pools and normalizes, and adds no prefix of its own.
    """
    token = settings.hf_token.get_secret_value() if settings.hf_token else None
    return SentenceTransformer(
        str(path) if path else settings.model.base,
        model_kwargs={"dtype": getattr(torch, dtype or settings.model.dtype)},
        token=token,
    )


def load_onnx(path: Path) -> OnnxModel:
    """Load an ONNX model that `quantize.py` wrote, to run on the CPU.

    Args:
        path: The folder with `model.onnx` and the tokenizer's files.

    Returns:
        The model and its tokenizer.
    """
    session = InferenceSession(
        str(path / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    return OnnxModel(session, AutoTokenizer.from_pretrained(path))


def add_lora(model: SentenceTransformer, lora: LoraSettings) -> None:
    """Add LoRA to the text model's layers and freeze every other weight.

    Args:
        model: The model. It is changed in place.
        lora: The run's `lora` settings.
    """
    transformer = _get_transformer(model)
    num_layers = transformer.model.config.get_text_config().num_hidden_layers
    layers = "|".join(str(i) for i in _select_layers(num_layers, lora.layers))
    modules = "|".join(lora.modules)
    # Name the text model: the vision and audio parts have modules with the same names.
    target = rf"language_model\.layers\.({layers})\.\w+\.({modules})"
    peft_model = get_peft_model(
        transformer.model,
        LoraConfig(r=lora.r, lora_alpha=lora.alpha, target_modules=target),
    )
    peft_model.print_trainable_parameters()
    # sentence-transformers types this as PreTrainedModel, but runs a PeftModel the same way.
    transformer.model = peft_model  # type: ignore[assignment]


def enable_checkpointing(model: SentenceTransformer) -> None:
    """Turn on gradient checkpointing in the text model. Call it before `add_lora`.

    Only the text model trains, and the audio model doesn't support checkpointing.

    Args:
        model: The model. It is changed in place.
    """
    text_model = _get_transformer(model).model.get_submodule("language_model")
    if not isinstance(text_model, PreTrainedModel):
        raise TypeError(f"Expected a text model, got {type(text_model).__name__}.")
    # Reentrant checkpointing gives LoRA no gradients when the inputs need none.
    text_model.activation_checkpointing_enable({"use_reentrant": False})


def save_lora(model: SentenceTransformer, path: Path) -> None:
    """Save only the LoRA weights, as a checkpoint.

    Args:
        model: A model that `add_lora` changed.
        path: The folder to write.
    """
    _get_peft_model(model).save_pretrained(str(path))


def load_lora(model: SentenceTransformer, path: Path) -> None:
    """Load LoRA weights that `save_lora` wrote.

    Args:
        model: A model that `add_lora` changed. It is changed in place.
        path: The checkpoint folder.
    """
    weights = load_file(path / "adapter_model.safetensors")
    set_peft_model_state_dict(_get_peft_model(model), weights)


def merge_lora(model: SentenceTransformer) -> None:
    """Fold the LoRA weights into the base weights and remove the LoRA layers.

    Args:
        model: A model that `add_lora` changed. It is changed in place.
    """
    _get_transformer(model).model = _get_peft_model(model).merge_and_unload()


def save_model(model: SentenceTransformer, path: Path) -> None:
    """Save the model with the base model's config, weight names, and vision and audio parts.

    Args:
        model: The model, merged if it had LoRA.
        path: The folder to write.
    """
    model.save(str(path))


def encode_texts(
    model: SentenceTransformer, texts: list[str], max_length: int, batch_size: int
) -> NDArray[np.float32]:
    """Encode texts into unit-length vectors.

    Texts are batched by length, so little padding is wasted. The MPS cache
    is emptied after each batch, or it runs an 8 GB Mac out of memory.

    Args:
        model: The embedding model.
        texts: Texts that already have their prefix.
        max_length: The most tokens read from each text; the rest is cut.
        batch_size: How many texts go through the model at once.

    Returns:
        One fp32 row per text, in the order of `texts`, whatever the model's format.
    """
    model.max_seq_length = max_length

    def encode_batch(batch: list[str]) -> NDArray[np.float32]:
        """Encode one batch and free the MPS cache."""
        vectors = model.encode(batch, normalize_embeddings=True)
        empty_cache(model)
        return np.asarray(vectors, dtype=np.float32)

    return _encode_by_length(texts, batch_size, encode_batch)


def encode_onnx(
    model: OnnxModel, texts: list[str], max_length: int, batch_size: int
) -> NDArray[np.float32]:
    """Encode texts into unit-length vectors with an ONNX model, as `encode_texts` does.

    Args:
        model: The ONNX model and its tokenizer.
        texts: Texts that already have their prefix.
        max_length: The most tokens read from each text; the rest is cut.
        batch_size: How many texts go through the model at once.

    Returns:
        One row per text, in the order of `texts`.
    """

    def encode_batch(batch: list[str]) -> NDArray[np.float32]:
        """Tokenize one batch and run it through the ONNX model."""
        tokens = model.tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )
        inputs = {
            name: tokens[name].astype(np.int64)
            for name in ["input_ids", "attention_mask"]
        }
        return np.asarray(model.session.run(None, inputs)[0])

    return _encode_by_length(texts, batch_size, encode_batch)


def empty_cache(model: SentenceTransformer) -> None:
    """Free the MPS cache. It keeps buffers for every new input shape.

    Args:
        model: The model, on any device. Only MPS has anything to free.
    """
    if model.device.type == "mps":
        torch.mps.empty_cache()


def _encode_by_length(
    texts: list[str],
    batch_size: int,
    encode_batch: Callable[[list[str]], NDArray[np.float32]],
) -> NDArray[np.float32]:
    """Encode texts in batches of similar length, and return them in the order of `texts`."""
    order = np.argsort([len(text) for text in texts])
    batches = [
        encode_batch([texts[i] for i in order[start : start + batch_size]])
        for start in range(0, len(texts), batch_size)
    ]
    return np.concatenate(batches)[np.argsort(order)]


def _get_transformer(model: SentenceTransformer) -> Transformer:
    """Return the module that holds the Hugging Face model."""
    transformer = model[0]
    if not isinstance(transformer, Transformer):
        raise TypeError(
            f"Expected a Transformer module first, got {type(transformer).__name__}."
        )
    return transformer


def _get_peft_model(model: SentenceTransformer) -> PeftModel:
    """Return the LoRA-wrapped model that `add_lora` made."""
    peft_model = _get_transformer(model).model
    if not isinstance(peft_model, PeftModel):
        raise TypeError("The model has no LoRA.")
    return peft_model


def _select_layers(num_layers: int, layers: Literal["all"] | int) -> range:
    """Return the indexes of the layers that get LoRA.

    Args:
        num_layers: How many layers the text model has.
        layers: `lora.layers`: `all`, or how many layers to take from the top.

    Returns:
        The layer indexes.
    """
    if layers == "all":
        return range(num_layers)
    if not 1 <= layers <= num_layers:
        raise ValueError(
            f"lora.layers must be 'all' or 1 to {num_layers}, not {layers}."
        )
    return range(num_layers - layers, num_layers)
