# Fantasy Sketch Classifier

A player sketches an object for a fantasy map. The classifier predicts which of ten objects the player meant to draw.

## Dataset

The project uses grayscale drawings from Google's [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Each image is 28 × 28 pixels. Its label is the prompt the player received, so some drawings are ambiguous or incomplete.

The ten classes are sword, axe, crown, skull, castle, dragon, key, mushroom, bat and campfire.
We remove blank images and every copy of any repeated bitmap across the ten source files.
We then sample 50,000 drawings per class without replacement using seed 42 and shuffle each split independently.

| Split      | Per class | Drawings |
| ---------- | --------: | -------: |
| Train      |    40,000 |  400,000 |
| Validation |     5,000 |   50,000 |
| Test       |     5,000 |   50,000 |

The splits share no identical images. The bitmap files do not identify artists, so the same artist may appear in different splits.

## Setup

Install [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Run these commands from the repository root to create a Python 3.13 environment and enable the code checks.

```sh
uv sync --locked
uv run pre-commit install
uv run pre-commit run -a
```

## Check the dataset

Run the following command from the repository root. On first use it downloads the 133 MB archive from Cloudflare R2 through DVC without credentials. It checks the class counts and prints the batch shapes for each split.

```sh
uv run sketch check-data
```

To try a smaller batch, run `uv run sketch check-data data.batch_size=32`.
The CLI uses Fire and the Hydra Compose API. [quickdraw.yaml](configs/data/quickdraw.yaml) sets the dataset path, class order and default batch size of 512.

[`make_loader(config, split)`](fantasy_sketch_classifier/data.py) reads one split from `data/sketches.npz` and shuffles only the training set.
Each batch contains float32 images of shape `(batch, 1, 28, 28)` scaled to [0, 1] and int64 labels of shape `(batch,)`.

## Storage

DVC uses separate public remotes for drawings (`data`) and trained weights (`models`).
For uploads, configure S3 remotes in the Git-ignored `.dvc/config.local` and keep the R2 keys in a named AWS credentials profile.
