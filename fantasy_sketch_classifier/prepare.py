"""Build the balanced Quick, Draw! archive for DVC."""

from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from omegaconf import DictConfig


def _load_drawings(data: DictConfig, class_name: str) -> np.ndarray:
    path = Path(data.raw_dir) / f"{class_name}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".part")
        urlretrieve(f"{data.source}/{path.name}", temporary)
        temporary.replace(path)

    drawings = np.load(path, mmap_mode="r")
    return drawings.reshape(len(drawings), 1, data.image_size, data.image_size)


def _sample_classes(data: DictConfig, rng: np.random.Generator) -> list[np.ndarray]:
    if len(set(data.classes)) != len(data.classes):
        raise ValueError("Each class must appear only once")
    drawings_by_class = {name: _load_drawings(data, name) for name in data.classes}

    # Count across classes so a drawing with conflicting labels is excluded entirely.
    occurrences = Counter(
        image.tobytes() for drawings in drawings_by_class.values() for image in drawings
    )

    sample_size = sum(data.per_class.values())
    samples = []
    for name, drawings in drawings_by_class.items():
        candidates = [
            index
            for index, image in enumerate(drawings)
            if image.any() and occurrences[image.tobytes()] == 1
        ]
        if len(candidates) < sample_size:
            raise ValueError(
                f"{name} has {len(candidates)} usable drawings, need {sample_size}"
            )
        indices = rng.choice(candidates, size=sample_size, replace=False)
        samples.append(drawings[indices])
    return samples


def _make_splits(
    samples: list[np.ndarray], per_class: DictConfig, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Take disjoint slices from each class, then shuffle images and labels together."""
    splits = {}
    class_ids = np.arange(len(samples))
    start = 0
    for split, count in per_class.items():
        stop = start + count
        images = np.concatenate([drawings[start:stop] for drawings in samples])
        labels = np.repeat(class_ids, count)
        order = rng.permutation(len(labels))
        splits[f"{split}_images"] = images[order]
        splits[f"{split}_labels"] = labels[order]
        start = stop
    return splits


def prepare_data(config: DictConfig) -> None:
    data = config.data
    rng = np.random.default_rng(config.seed)
    samples = _sample_classes(data, rng)
    splits = _make_splits(samples, data.per_class, rng)

    output = Path(data.path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, classes=list(data.classes), **splits)
    temporary.replace(output)
