"""Fit SketchCNN with Lightning and track the run in MLflow."""

import subprocess
from copy import deepcopy
from pathlib import Path

import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.loggers import MLFlowLogger
from torch.nn.functional import cross_entropy
from torchmetrics.classification import MulticlassConfusionMatrix

from fantasy_sketch_classifier.data import make_loader
from fantasy_sketch_classifier.export import export_onnx
from fantasy_sketch_classifier.model import SketchCNN
from fantasy_sketch_classifier.plots import save_plots


class SketchTask(pl.LightningModule):
    def __init__(self, config: DictConfig) -> None:
        super().__init__()
        num_classes = len(config.data.classes)
        self.network = SketchCNN(
            num_classes, image_size=config.data.image_size, **config.model
        )
        self.learning_rate = config.train.learning_rate
        self.val_matrix = MulticlassConfusionMatrix(num_classes)
        self.best_accuracy = float("-inf")

    def _step(self, batch, stage: str) -> torch.Tensor:
        images, labels = batch
        logits = self.network(images)
        loss = cross_entropy(logits, labels)
        predictions = logits.argmax(dim=1)
        accuracy = (predictions == labels).float().mean()

        if stage == "val":
            self.val_matrix.update(predictions, labels)

        self.log_dict(
            {f"{stage}_loss": loss, f"{stage}_accuracy": accuracy},
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        return loss

    def training_step(self, batch, batch_idx) -> torch.Tensor:
        return self._step(batch, "train")

    def on_validation_epoch_start(self) -> None:
        self.val_matrix.reset()

    def validation_step(self, batch, batch_idx) -> None:
        self._step(batch, "val")

    def on_validation_end(self) -> None:
        """Keep an independent snapshot of the best epoch, skipping the sanity run."""
        if self.trainer.sanity_checking:
            return

        accuracy = self.trainer.callback_metrics["val_accuracy"].item()
        if accuracy > self.best_accuracy:
            self.best_accuracy = accuracy
            self.best_weights = deepcopy(self.network.state_dict())
            self.best_matrix = self.val_matrix.clone().cpu()

    def configure_optimizers(self) -> torch.optim.Adam:
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)


def _make_logger(config: DictConfig) -> MLFlowLogger:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    logger = MLFlowLogger(
        **config.train.mlflow, tags={"mlflow.source.git.commit": commit}
    )
    logger.log_hyperparams(OmegaConf.to_container(config, resolve=True))
    return logger


def fit(config: DictConfig) -> None:
    path = Path(config.train.onnx_path)
    if path.suffix != ".onnx":
        raise ValueError("The output filename must end in .onnx")
    if path.resolve() == Path(config.onnx.path).resolve():
        raise ValueError("Choose a training output separate from the published model.")
    if config.train.max_epochs < 1:
        raise ValueError("Training requires at least one epoch.")

    pl.seed_everything(config.seed)
    train_loader = make_loader(config, "train")
    val_loader = make_loader(config, "val")
    task = SketchTask(config)
    logger = _make_logger(config)
    trainer = pl.Trainer(
        max_epochs=config.train.max_epochs,
        accelerator=config.train.accelerator,
        devices=1,
        enable_checkpointing=False,
        logger=logger,
    )
    trainer.fit(task, train_loader, val_loader)
    if trainer.interrupted:
        return

    classes = list(config.data.classes)
    task.network.load_state_dict(task.best_weights)
    export_onnx(task.network, classes, path, config.onnx.opset)
    save_plots(logger, Path(config.train.plots_dir), task.best_matrix, classes)
    print(f"Best validation accuracy: {task.best_accuracy:.2%}")
    print(f"ONNX model: {path}")
