"""Turn a run's model into the variants in `quantize.model_variants`."""

import argparse
import tempfile
from pathlib import Path

import torch

# onnxruntime ships no type hints.
from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import-untyped]
from sentence_transformers import SentenceTransformer
from torch import Tensor

from lyrics_embedding.config import Settings, Variant, load_settings
from lyrics_embedding.model import load_model, save_model


class _TextEncoder(torch.nn.Module):
    """Wrap a model so that it takes token ids and returns unit-length vectors."""

    def __init__(self, model: SentenceTransformer) -> None:
        """Keep the model to wrap."""
        super().__init__()
        self.model = model

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        """Return one mean-pooled, normalized vector per text."""
        features = {"input_ids": input_ids, "attention_mask": attention_mask}
        vectors: Tensor = self.model(features)["sentence_embedding"]
        return vectors


def quantize_model(settings: Settings, source: Path | None, variant: Variant) -> Path:
    """Write one variant of a model to `OUTPUT_DIR/<name>/<variant>/`.

    fp32 and fp16 are saved for PyTorch. int8 is exported to ONNX and its
    weights are quantized, for ONNX Runtime on the CPU.

    Args:
        settings: The run's settings.
        source: The model's folder, such as the merged model. None uses `model.base`.
        variant: The variant to write.

    Returns:
        The variant's folder.
    """
    path = settings.output_dir / settings.name / variant
    match variant:
        case "fp32":
            save_model(load_model(settings, source, "float32"), path)
        case "fp16":
            save_model(load_model(settings, source, "float16"), path)
        case "int8":
            _save_int8(load_model(settings, source, "float32").cpu(), path)
    return path


def export_onnx(model: SentenceTransformer, path: Path) -> None:
    """Export the model's text path to ONNX, with pooling and normalization inside.

    The batch size and the text length can change from call to call.

    Args:
        model: The model, on the CPU.
        path: The `.onnx` file to write.
    """
    features = model.preprocess(["a short text", "a slightly longer text"])
    shape = {0: torch.export.Dim("batch"), 1: torch.export.Dim("length")}
    torch.onnx.export(
        _TextEncoder(model).eval(),
        (features["input_ids"], features["attention_mask"]),
        str(path),
        input_names=["input_ids", "attention_mask"],
        output_names=["sentence_embedding"],
        dynamic_shapes={"input_ids": shape, "attention_mask": shape},
        dynamo=True,
    )


def measure_size(path: Path) -> int:
    """Return the total size of the files in a folder, in bytes.

    Args:
        path: The folder, such as a variant's.

    Returns:
        The size in bytes.
    """
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def main() -> None:
    """Write each variant of a run's model and print its size on disk.

    A run with `lora` uses its merged model, and any other run the base model.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    settings = load_settings(args.config)
    if settings.quantize is None:
        print(f"{settings.name} has no quantize settings, so it is not quantized.")
        return
    source = settings.output_dir / settings.name / "merged" if settings.lora else None
    for variant in settings.quantize.model_variants:
        path = quantize_model(settings, source, variant)
        print(f"{variant}: {measure_size(path) / 1e6:.0f} MB in {path}")


def _save_int8(model: SentenceTransformer, path: Path) -> None:
    """Export the model to ONNX, quantize its weights to int8, and save its tokenizer."""
    path.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        fp32_path = Path(folder) / "model.onnx"
        export_onnx(model, fp32_path)
        quantize_dynamic(fp32_path, path / "model.onnx", weight_type=QuantType.QInt8)
    model.tokenizer.save_pretrained(path)


if __name__ == "__main__":
    main()
