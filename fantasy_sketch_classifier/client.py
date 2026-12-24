"""Lightweight inference client shared by the CLI and Telegram bot."""

import json
from math import exp

import requests


def top_prediction(logits: list[float], classes: list[str]) -> tuple[str, float]:
    """Return the winning label and its softmax score."""
    best = max(logits)
    score = 1 / sum(exp(value - best) for value in logits)
    return classes[logits.index(best)], score


class TritonClient:
    def __init__(self, url: str, timeout: int = 10) -> None:
        self.url = f"{url.rstrip('/')}/v2/models/sketch"
        self.timeout = timeout
        response = requests.get(f"{self.url}/config", timeout=timeout)
        response.raise_for_status()
        model = response.json()
        self.classes = json.loads(model["parameters"]["classes"]["string_value"])
        self.image_size = int(model["input"][0]["dims"][-1])

    def predict(self, pixels: list[float]) -> tuple[str, float]:
        image = {
            "name": "images",
            "datatype": "FP32",
            "shape": [1, 1, self.image_size, self.image_size],
            "data": pixels,
        }
        response = requests.post(
            f"{self.url}/infer", json={"inputs": [image]}, timeout=self.timeout
        )
        response.raise_for_status()
        logits = response.json()["outputs"][0]["data"]
        return top_prediction(logits, self.classes)
