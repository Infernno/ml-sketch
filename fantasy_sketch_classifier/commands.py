"""Command-line entry point for the sketch classifier."""

import sys
from pathlib import Path

import fire
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from fantasy_sketch_classifier.data import make_loader
from fantasy_sketch_classifier.engine import build_engine
from fantasy_sketch_classifier.infer import predict
from fantasy_sketch_classifier.train import fit


def load_config(overrides: tuple[str, ...] = ()) -> DictConfig:
    config_dir = Path.cwd() / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        return compose(config_name="config", overrides=list(overrides))


def check_data(*overrides: str) -> None:
    """Check class balance and show the first batch of each split."""
    config = load_config(overrides)
    num_classes = len(config.data.classes)
    for split in ("train", "val", "test"):
        loader = make_loader(config, split)
        _, targets = loader.dataset.tensors
        counts = targets.bincount().tolist()
        per_class = len(targets) // num_classes
        if counts != [per_class] * num_classes:
            raise ValueError(f"Unexpected class counts in {split}: {counts}")

        images, labels = next(iter(loader))
        print(
            f"{split}: {len(targets):,} drawings, {per_class:,} per class, "
            f"images {tuple(images.shape)}, labels {tuple(labels.shape)}"
        )


def train(*overrides: str) -> None:
    """Train the CNN and export the best validation model to ONNX."""
    # MLflow prints emoji in run links, even when output is redirected on Windows.
    if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    fit(load_config(overrides))


def infer(image: str, *overrides: str) -> None:
    """Classify a sketch from a local image file."""
    label, score = predict(Path(image), load_config(overrides))
    print(f"{label} ({score:.1%})")


def build_tensorrt(*overrides: str) -> None:
    """Build a TensorRT engine from the ONNX model on the current GPU."""
    path = build_engine(load_config(overrides))
    print(f"TensorRT engine: {path}")


def main() -> None:
    fire.Fire(
        {
            "check-data": check_data,
            "train": train,
            "infer": infer,
            "build-engine": build_tensorrt,
        }
    )


if __name__ == "__main__":
    main()
