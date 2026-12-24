"""Export the trained CNN as a single ONNX file with its class labels."""

import json
from pathlib import Path

import onnx
import torch

from fantasy_sketch_classifier.model import SketchCNN


def export_onnx(network: SketchCNN, classes: list[str], path: Path, opset: int) -> None:
    # A batch of one can make the exporter fix the batch dimension at one.
    example = torch.zeros(2, 1, network.image_size, network.image_size)
    program = torch.onnx.export(
        network.cpu().eval(),
        (example,),
        input_names=["images"],
        output_names=["logits"],
        dynamic_shapes={"images": {0: torch.export.Dim("batch")}},
        opset_version=opset,
        verbose=False,
    )
    model = program.model_proto
    # PyTorch's node metadata includes local source paths and stack traces.
    for node in model.graph.node:
        node.ClearField("metadata_props")
    onnx.helper.set_model_props(model, {"classes": json.dumps(classes)})
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, path)
