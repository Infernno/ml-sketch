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

## Download the dataset

For the published dataset, download the archive from Cloudflare R2 through DVC. No credentials are required.

```sh
uv run dvc pull data/sketches.npz.dvc
```

`data/sketches.npz` stores `classes` in label order and paired arrays for each split (`train`, `val`, `test`).
For example, `train_images` contains uint8 pixels shaped `(400000, 1, 28, 28)` and `train_labels` contains integer class indices.

## Storage

DVC uses separate public remotes for drawings (`data`) and trained weights (`models`).
For uploads, configure S3 remotes in the Git-ignored `.dvc/config.local` and keep the R2 keys in a named AWS credentials profile.
