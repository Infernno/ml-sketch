<a href="https://t.me/mlops_classifier_bot">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/try-on-telegram-mobile.webp">
    <img src="docs/try-on-telegram.webp" alt="Try Fantasy Sketch on Telegram — @mlops_classifier_bot">
  </picture>
</a>

# Fantasy Sketch Classifier

Draw one object for a fantasy map. The classifier returns the most likely of ten labels and its softmax score.
It reached **90.36% accuracy** on 50,000 validation drawings.

![Training examples of a sword, axe, crown, skull, castle, dragon, key, mushroom, bat and campfire](docs/sketches.png)

## Dataset and model

The dataset covers ten categories from Google's [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
Each label is the prompt the player received. The sample excludes blank and duplicate images.
Each class contains 50,000 drawings sampled with seed 42 and split 80/10/10 across training, validation and test sets.
No identical images appear across splits.

[SketchCNN](fantasy_sketch_classifier/model.py) takes a 28 × 28 grayscale image scaled to [0, 1].
Each block applies a 3 × 3 convolution, ReLU and 2 × 2 max pooling.

```text
1 × 28 × 28 → 16 × 14 × 14 → 32 × 7 × 7 → flatten → 1,568 features → 10 logits
```

The [training script](fantasy_sketch_classifier/train.py) uses PyTorch Lightning, Adam and cross-entropy loss.
The [published model](models/sketch.onnx.dvc) comes from epoch 10, which had the highest validation accuracy.

| Split           | Drawings | Accuracy | Loss (epoch 1 → 10) |
| --------------- | -------: | -------: | ------------------: |
| Train           |  400,000 |   90.48% |       0.688 → 0.326 |
| Validation      |   50,000 |   90.36% |       0.490 → 0.341 |
| Test (held out) |   50,000 |        — |                   — |

The most common error was mistaking a bat for a dragon (522 of 5,000 validation bats).
See the [confusion matrix](plots/confusion_matrix.png), [accuracy](plots/accuracy.png) and [loss](plots/loss.png).

## Setup

Install Git and [uv](https://docs.astral.sh/uv/) for Python 3.13. Run all commands from the repository root.

```sh
uv sync --locked
uv run pre-commit install
uv run pre-commit run -a
```

DVC downloads data and weights on demand from separate public R2 buckets without credentials.
Run `uv run sketch check-data` to fetch the 133 MB dataset and verify class counts.
To [rebuild the dataset](fantasy_sketch_classifier/prepare.py) from scratch, run `uv run sketch prepare`. This caches about 1 GB in `data/raw/` and replaces `data/sketches.npz` locally.

## Train

Start MLflow in one terminal and train on CPU or GPU in another.

```sh
# Terminal 1
uv run mlflow server --host 127.0.0.1 --port 8080

# Terminal 2
uv run sketch train
```

Training exports the best validation epoch to `outputs/sketch.onnx` and saves three charts in `plots/`.
[MLflow](http://127.0.0.1:8080) records metrics, charts, [Hydra settings](configs/config.yaml) and the Git commit.
This two-epoch run keeps its files in `outputs/`.

```sh
uv run sketch train train.max_epochs=2 train.onnx_path=outputs/trial.onnx train.plots_dir=outputs/trial
```

## Infer

Replace `sketch.png` with a PNG or JPEG of one drawing on a plain or transparent background.
The [client](fantasy_sketch_classifier/infer.py) converts it to grayscale, crops the strokes, resizes and centers the drawing.
Both commands use ONNX Runtime on CPU.

```sh
# Published model from DVC
uv run sketch infer sketch.png

# Your trained model
uv run sketch infer sketch.png onnx.path=outputs/sketch.onnx
```

### Triton on CPU

The [Docker image](Dockerfile) includes Triton and the published ONNX model. The host needs Docker Compose with Linux x86-64 containers.
Triton shares a total quota of 0.25 CPU across logical CPUs 0 and 1. On a single-vCPU host, set `TRITON_CPUSET=0` in your shell before starting Compose.

```sh
docker compose up --build --wait
docker compose ps
uv run sketch infer sketch.png triton.url=http://127.0.0.1:8000
docker compose down
```

Compose binds port 8000 to localhost. On a CPU host, a CUDA driver warning is expected. Check for `healthy` in `docker compose ps`.
For a remote host, run the Docker commands there and open `ssh -N -L 8000:127.0.0.1:8000 user@server` before running the client locally.

### Telegram (optional)

The [drawing pad](miniapp/index.html) crops each sketch to a 28 × 28 grayscale image. Open it locally to draw and download a PNG.
For recognition in Telegram, the [bot](fantasy_sketch_classifier/bot.py) uses long polling and talks to Triton over Docker's internal network. It needs no public port and is limited to 0.10 CPU and 256 MiB.

1. Publish only the `miniapp/` directory on [Cloudflare Pages](https://developers.cloudflare.com/pages/get-started/direct-upload/) or another HTTPS host.
2. Set `WEBAPP_URL=https://your-project.pages.dev` in `.env` using the actual URL.
3. Save the [BotFather](https://t.me/BotFather) token in `secrets/telegram_token` (one line, readable by container UID 1000). Both local files are ignored by Git.
4. Run `docker compose --profile bot up --build -d`. Send `/start` in a private chat, tap **Нарисовать** on the reply keyboard, draw one object and tap **Распознать**.

Stop both containers with `docker compose --profile bot down`.

## Build

Run `uv build` to create the Python package in `dist/`.
On an NVIDIA GPU with a CUDA 13 compatible driver, build `outputs/sketch.plan` from the published ONNX model.

```sh
uv run --extra tensorrt sketch build-engine
```

Append `onnx.path=outputs/sketch.onnx` to build from your own model.
The [TensorRT profile](configs/tensorrt/default.yaml) supports batches of 1–512 drawings.

<details>
<summary>Publish a trained model (maintainers)</summary>

Configure a local DVC remote named `models-write` with write access to the models bucket. Keep credentials outside Git.

```sh
cp outputs/sketch.onnx models/sketch.onnx
uv run dvc add models/sketch.onnx
uv run --extra publish dvc push -r models-write models/sketch.onnx.dvc
```

Commit the updated DVC pointer and charts together, then rebuild the Docker image.

</details>
