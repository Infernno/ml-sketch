"""Prepare and classify one hand-drawn image."""

from pathlib import Path

import numpy as np
import torch
from omegaconf import DictConfig
from PIL import Image, ImageOps, ImageStat

from fantasy_sketch_classifier.data import ensure_file, normalize
from fantasy_sketch_classifier.weights import load_weights


def _crop_strokes(path: Path, threshold: int) -> Image.Image:
    """Extract the drawing from a plain or transparent background."""
    with Image.open(path) as source:
        gray, alpha = ImageOps.exif_transpose(source).convert("LA").split()

    # On a transparent canvas the alpha channel already describes the strokes.
    if ImageStat.Stat(alpha).median[0] == 0:
        strokes = alpha
    else:
        background = ImageStat.Stat(gray).median[0]
        strokes = gray.point(lambda value: abs(value - background))

    bounds = strokes.point(lambda value: value > threshold).getbbox()
    if bounds is None:
        raise ValueError("No visible strokes. Use a plain, contrasting background.")
    return ImageOps.autocontrast(strokes.crop(bounds))


def prepare_image(
    path: Path, image_size: int, margin: int, background_threshold: int
) -> torch.Tensor:
    """Center the drawing and return a batch with one grayscale image."""
    available = image_size - 2 * margin
    if margin < 0 or available <= 0:
        raise ValueError("The margin must leave room for the drawing.")

    drawing = _crop_strokes(path, background_threshold)
    scale = available / max(drawing.size)
    size = tuple(max(1, round(length * scale)) for length in drawing.size)
    drawing = drawing.resize(size, Image.Resampling.LANCZOS)

    canvas = Image.new("L", (image_size, image_size))
    offset = ((image_size - drawing.width) // 2, (image_size - drawing.height) // 2)
    canvas.paste(drawing, offset)
    pixels = torch.from_numpy(np.array(canvas))
    return normalize(pixels).reshape(1, 1, image_size, image_size)


@torch.inference_mode()
def predict(path: Path, config: DictConfig) -> tuple[str, float]:
    checkpoint = Path(config.checkpoint)
    ensure_file(checkpoint, "models")
    network, classes = load_weights(checkpoint)
    image = prepare_image(path, network.image_size, **config.infer)
    scores = network(image).softmax(dim=1)
    score, index = scores[0].max(dim=0)
    return classes[index.item()], score.item()
