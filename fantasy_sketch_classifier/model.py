"""CNN for classifying grayscale sketches."""

from torch import Tensor, nn


class SketchCNN(nn.Module):
    def __init__(
        self,
        num_classes: int,
        channels: tuple[int, int] = (16, 32),
        kernel_size: int = 3,
        pool_size: int = 2,
        image_size: int = 28,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        first_channels, second_channels = channels

        self.conv1 = nn.Conv2d(1, first_channels, kernel_size, padding="same")
        self.conv2 = nn.Conv2d(
            first_channels, second_channels, kernel_size, padding="same"
        )

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(pool_size)

        pooled_size = image_size // pool_size // pool_size
        self.head = nn.Linear(second_channels * pooled_size**2, num_classes)

    def forward(self, images: Tensor) -> Tensor:
        """Return one raw logit per class for each sketch in the batch."""
        features = self.pool(self.relu(self.conv1(images)))
        features = self.pool(self.relu(self.conv2(features)))
        return self.head(features.flatten(start_dim=1))
