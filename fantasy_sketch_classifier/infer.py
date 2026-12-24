"""Prepare and classify one hand-drawn image."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import requests
import torch
from omegaconf import DictConfig
from PIL import Image, ImageOps, ImageStat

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


def _predict_local(path: Path, config: DictConfig) -> tuple[torch.Tensor, list[str]]:
    model_path = Path(config.onnx.path)
    ensure_file(model_path, "models")
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    classes = json.loads(session.get_modelmeta().custom_metadata_map["classes"])

    image_input = session.get_inputs()[0]
    image = prepare_image(path, image_input.shape[-1], **config.infer)
    logits = session.run(["logits"], {image_input.name: image.numpy()})[0]
    return torch.from_numpy(logits[0]), classes


def _predict_triton(path: Path, config: DictConfig) -> tuple[torch.Tensor, list[str]]:
    url = f"{config.triton.url.rstrip('/')}/v2/models/sketch"
    timeout = config.triton.timeout
    response = requests.get(f"{url}/config", timeout=timeout)
    response.raise_for_status()
    model = response.json()
    classes = json.loads(model["parameters"]["classes"]["string_value"])
    image_size = int(model["input"][0]["dims"][-1])

    image = prepare_image(path, image_size, **config.infer)
    images = {
        "name": "images",
        "datatype": "FP32",
        "shape": list(image.shape),
        "data": image.flatten().tolist(),
    }
    response = requests.post(f"{url}/infer", json={"inputs": [images]}, timeout=timeout)
    response.raise_for_status()
    logits = response.json()["outputs"][0]["data"]
    return torch.tensor(logits), classes


def predict(path: Path, config: DictConfig) -> tuple[str, float]:
    if config.triton.url:
        logits, classes = _predict_triton(path, config)
    else:
        logits, classes = _predict_local(path, config)

    scores = logits.softmax(dim=0)
    score, index = scores.max(dim=0)
    return classes[index.item()], score.item()
