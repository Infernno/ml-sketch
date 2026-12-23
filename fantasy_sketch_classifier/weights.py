"""Store CNN weights, model settings and label order in one safetensors file."""

import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from fantasy_sketch_classifier.model import SketchCNN


def save_weights(
    path: Path, state: dict, model_config: dict, classes: list[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"model": json.dumps(model_config), "classes": json.dumps(classes)}
    save_file(state, path, metadata=metadata)


def load_weights(path: Path) -> tuple[SketchCNN, list[str]]:
    with safe_open(path, framework="pt", device="cpu") as weights:
        metadata = weights.metadata()
        classes = json.loads(metadata["classes"])
        network = SketchCNN(len(classes), **json.loads(metadata["model"]))
        state = {key: weights.get_tensor(key) for key in weights.keys()}
        network.load_state_dict(state)
    return network.eval(), classes
