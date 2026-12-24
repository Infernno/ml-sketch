"""Include the ONNX class order in the Triton model configuration."""

import json
from pathlib import Path
from string import Template

import onnx


def configure_server() -> None:
    model = onnx.load("models/sketch.onnx")
    metadata = {item.key: item.value for item in model.metadata_props}
    template = Template(Path("config.pbtxt.in").read_text(encoding="utf-8"))
    config = template.substitute(classes=json.dumps(metadata["classes"]))
    Path("config.pbtxt").write_text(config, encoding="utf-8")


if __name__ == "__main__":
    configure_server()
