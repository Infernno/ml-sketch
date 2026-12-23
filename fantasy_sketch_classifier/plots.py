"""Plot learning curves and the best model's validation errors."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from pytorch_lightning.loggers import MLFlowLogger
from torchmetrics.classification import MulticlassConfusionMatrix


def _history(logger: MLFlowLogger, metric: str) -> np.ndarray:
    history = logger.experiment.get_metric_history(logger.run_id, metric)
    history.sort(key=lambda point: point.step)
    return np.array([point.value for point in history])


def _curve(logger: MLFlowLogger, metric: str, title: str, scale: int = 1) -> Figure:
    train = _history(logger, f"train_{metric}") * scale
    validation = _history(logger, f"val_{metric}") * scale
    epochs = range(1, len(train) + 1)

    figure = Figure(figsize=(9, 5), dpi=150, layout="constrained")
    axis = figure.subplots()
    axis.plot(epochs, train, "o-", label="Train")
    axis.plot(epochs, validation, "s--", label="Validation")
    axis.set(xlabel="Epoch", title=title)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    return figure


def save_plots(
    logger: MLFlowLogger,
    directory: Path,
    matrix: MulticlassConfusionMatrix,
    classes: list[str],
) -> None:
    confusion = Figure(figsize=(9, 8), dpi=150, layout="constrained")
    axis = confusion.subplots()
    matrix.plot(ax=axis, labels=classes, cmap="Blues")
    axis.set_title("Validation confusion matrix")
    axis.tick_params(axis="y", labelrotation=0)

    charts = {
        "loss": _curve(logger, "loss", "Cross-entropy loss"),
        "accuracy": _curve(logger, "accuracy", "Accuracy (%)", scale=100),
        "confusion_matrix": confusion,
    }
    directory.mkdir(parents=True, exist_ok=True)
    for name, figure in charts.items():
        path = directory / f"{name}.png"
        figure.savefig(path)
        logger.experiment.log_artifact(logger.run_id, str(path), "plots")
