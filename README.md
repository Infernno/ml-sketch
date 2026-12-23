# Fantasy Sketch Classifier

A player sketches an object for a fantasy map. The classifier predicts which of ten objects the player meant to draw.

## Dataset

The project uses grayscale drawings from Google's [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Each image is 28 × 28 pixels. Its label is the prompt the player received, so some drawings are ambiguous or incomplete.

The ten classes are sword, axe, crown, skull, castle, dragon, key, mushroom, bat and campfire.
The planned subset has 12,500 drawings per class, for a total of 125,000.

## Setup

Install [Git](https://git-scm.com/) and [uv](https://docs.astral.sh/uv/getting-started/installation/).
Run these commands from the repository root to create a Python 3.13 environment and enable the code checks.

```sh
uv sync --locked
uv run pre-commit install
uv run pre-commit run -a
```

## Storage

DVC uses two public Cloudflare R2 remotes. `data` is the default for drawings and `models` stores trained weights. Downloads require no credentials.

For uploads, configure S3 remotes in the Git-ignored `.dvc/config.local` and keep the R2 keys in a named AWS credentials profile.
