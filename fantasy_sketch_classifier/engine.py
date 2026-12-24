"""Build a local TensorRT engine for the exported sketch classifier."""

from importlib import import_module
from pathlib import Path

from omegaconf import DictConfig

from fantasy_sketch_classifier.data import ensure_file


def build_engine(config: DictConfig) -> Path:
    try:
        trt = import_module("tensorrt")
    except ModuleNotFoundError as error:
        if error.name != "tensorrt":
            raise
        hint = "Run 'uv run --extra tensorrt sketch build-engine'."
        raise RuntimeError(hint) from error

    source = Path(config.onnx.path)
    target = Path(config.tensorrt.path)
    batch = config.tensorrt.batch
    if target.suffix != ".plan" or source.resolve() == target.resolve():
        raise ValueError("Choose a separate .plan file for the TensorRT engine.")
    if not 1 <= batch.min <= batch.opt <= batch.max:
        raise ValueError("Batch sizes must satisfy 1 <= min <= opt <= max.")

    ensure_file(source, "models")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(source)):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("\n".join([f"Cannot read {source}", *errors]))

    images = network.get_input(0)
    image_shape = tuple(images.shape)[1:]
    profile = builder.create_optimization_profile()
    profile.set_shape(
        images.name,
        (batch.min, *image_shape),
        (batch.opt, *image_shape),
        (batch.max, *image_shape),
    )
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    if options.add_optimization_profile(profile) < 0:
        raise RuntimeError("TensorRT rejected the batch profile.")
    engine = builder.build_serialized_network(network, options)
    if engine is None:
        raise RuntimeError(f"TensorRT could not build an engine from {source}")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(bytes(engine))
    return target
