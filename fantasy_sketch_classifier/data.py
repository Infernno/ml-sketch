"""Fetch missing files from DVC and load the Quick, Draw! splits."""

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from dvc.repo import Repo
from omegaconf import DictConfig
from torch.utils.data import DataLoader, TensorDataset, default_collate


def ensure_file(path: Path, remote: str) -> None:
    if path.is_file():
        return
    pointer = path.with_suffix(path.suffix + ".dvc")
    if not pointer.is_file():
        raise FileNotFoundError(f"Missing {path} and its DVC pointer {pointer}")
    with Repo() as repo:
        repo.pull(targets=[str(pointer)], remote=remote)


def load_split(data: DictConfig, split: str) -> TensorDataset:
    path = Path(data.path)
    ensure_file(path, "data")

    with np.load(path) as archive:
        if archive["classes"].tolist() != list(data.classes):
            raise ValueError("Class order differs between the dataset and the config")
        images = torch.from_numpy(archive[f"{split}_images"])
        labels = torch.from_numpy(archive[f"{split}_labels"]).long()
    expected = (1, data.image_size, data.image_size)
    if images.shape[1:] != expected:
        raise ValueError(f"Expected images of shape {expected}, got {images.shape[1:]}")
    return TensorDataset(images, labels)


def normalize(images: torch.Tensor) -> torch.Tensor:
    return images.float() / torch.iinfo(images.dtype).max


def normalize_batch(samples) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the dataset in uint8 and scale only the current batch to [0, 1]."""
    images, labels = default_collate(samples)
    return normalize(images), labels


def make_loader(
    config: DictConfig, split: Literal["train", "val", "test"]
) -> DataLoader:
    dataset = load_split(config.data, split)
    return DataLoader(
        dataset,
        batch_size=config.data.batch_size,
        shuffle=split == "train",
        generator=torch.Generator().manual_seed(config.seed),
        collate_fn=normalize_batch,
    )


def check_splits(config: DictConfig) -> None:
    num_classes = len(config.data.classes)
    for split in ("train", "val", "test"):
        loader = make_loader(config, split)
        images, labels = loader.dataset.tensors
        counts = labels.bincount().tolist()
        per_class = len(labels) // num_classes
        if not per_class or counts != [per_class] * num_classes:
            raise ValueError(f"Unexpected class counts in {split}: {counts}")

        batch, targets = next(iter(loader))
        print(
            f"{split}: {len(images):,} drawings, {per_class:,} per class, "
            f"images {tuple(batch.shape)}, labels {tuple(targets.shape)}"
        )
