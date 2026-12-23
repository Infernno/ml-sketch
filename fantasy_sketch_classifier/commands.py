"""Command-line entry point for the sketch classifier."""

from pathlib import Path

import fire
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from fantasy_sketch_classifier.data import make_loader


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


def main() -> None:
    fire.Fire({"check-data": check_data})


if __name__ == "__main__":
    main()
