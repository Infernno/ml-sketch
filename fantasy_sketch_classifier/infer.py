"""Prepare and classify one hand-drawn image."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from omegaconf import DictConfig
from PIL import Image, ImageOps, ImageStat

from fantasy_sketch_classifier.client import TritonClient, top_prediction
from fantasy_sketch_classifier.data import ensure_file, normalize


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


def predict(path: Path, config: DictConfig) -> tuple[str, float]:
    if config.triton.url:
        client = TritonClient(config.triton.url, config.triton.timeout)
        image = prepare_image(path, client.image_size, **config.infer)
        return client.predict(image.flatten().tolist())

    model_path = Path(config.onnx.path)
    ensure_file(model_path, "models")
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    classes = json.loads(session.get_modelmeta().custom_metadata_map["classes"])

    image_input = session.get_inputs()[0]
    image = prepare_image(path, image_input.shape[-1], **config.infer)
    logits = session.run(["logits"], {image_input.name: image.numpy()})[0]
    return top_prediction(logits[0].tolist(), classes)
