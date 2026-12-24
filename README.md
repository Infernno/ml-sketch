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

## Model

[`SketchCNN`](fantasy_sketch_classifier/model.py) applies two blocks of convolution, ReLU and max pooling.
With the [default settings](configs/model/cnn.yaml), a grayscale sketch goes from `1 × 28 × 28` to `16 × 14 × 14` and then `32 × 7 × 7`.
The classifier flattens those 1,568 features and returns one logit per class.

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

## Train

Start MLflow in a separate terminal if it is not already running.

```sh
uv run mlflow server --host 127.0.0.1 --port 8080
```

From the repository root, run the following command.

```sh
uv run sketch train
```

Training fetches the dataset through DVC if needed. Lightning trains for 10 epochs with Adam and cross-entropy loss on one GPU or CPU.
The [training module](fantasy_sketch_classifier/train.py) keeps the weights and confusion matrix from the epoch with the highest validation accuracy in memory.
At the end of training, it automatically [exports](fantasy_sketch_classifier/export.py) that model to `models/sketch.onnx`, replacing any previous file.
The test set stays separate.

[MLflow](http://127.0.0.1:8080) records the configuration, Git commit, loss and accuracy for training and validation.
The [loss](plots/loss.png) and [accuracy](plots/accuracy.png) charts compare training and validation on the same axes.
The [confusion matrix](plots/confusion_matrix.png) shows validation counts for the best epoch.
Rows are the requested objects and columns are the model's predictions.

The [published ONNX model](models/sketch.onnx.dvc) reached 90.35% validation accuracy after 10 epochs with seed 42.
Validation loss fell from 0.490 to 0.341.

To try a short run without replacing the default model or plots, override the [training settings](configs/train/default.yaml) and [ONNX output path](configs/onnx/default.yaml).

```sh
uv run sketch train train.max_epochs=2 onnx.path=outputs/trial/sketch.onnx train.plots_dir=outputs/trial/plots
```

### ONNX export

The ONNX file contains the CNN graph, weights and ordered class names in the `classes` metadata field.
Its input `images` is a float32 tensor of shape `(batch, 1, 28, 28)` with values in [0, 1].
Its output `logits` has shape `(batch, 10)`. The batch size is dynamic.
ONNX Runtime and PyTorch predicted the same class for all 50,000 validation drawings with the published model.

### Build a TensorRT engine

On a machine with an NVIDIA GPU and a CUDA 13 compatible driver, run this command from the repository root.

```sh
uv run --extra tensorrt sketch build-engine
```

The command installs TensorRT, downloads the ONNX file through DVC if needed and builds `outputs/sketch.plan` locally.
Rebuild the engine on the target machine when the GPU, platform or TensorRT version changes. See [NVIDIA's engine compatibility guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html).

The [batch profile](configs/tensorrt/default.yaml) accepts 1 to 512 drawings and optimizes for batches of 32.
On an RTX 5070, TensorRT and ONNX Runtime predicted the same class for all 50,000 validation drawings.

For single-image requests, you can build a separate engine with a smaller profile.

```sh
uv run --extra tensorrt sketch build-engine tensorrt.batch.opt=1 tensorrt.batch.max=1 tensorrt.path=outputs/single.plan
```

## Infer

### Local prediction

Draw one object with clear strokes on a plain light, dark or transparent background.
Pass the path to your PNG or JPEG from the repository root.

```sh
uv run sketch infer "my sketch.png"
```

The first run downloads the published ONNX file from the `models` DVC remote if it is missing.
ONNX Runtime runs the CNN on the CPU. Prediction needs neither MLflow nor the training dataset.
To use the model from the short run, append `onnx.path=outputs/trial/sketch.onnx`.

The [image loader](fantasy_sketch_classifier/infer.py) converts the image to grayscale and uses opacity for transparent backgrounds.
It crops the strokes, resizes them proportionally to fit within 26 × 26 pixels and centers them on a black 28 × 28 canvas.
It then scales the pixels to [0, 1] just like the training loader.
The output shows the most likely class and its softmax score. The model always chooses one of the ten classes for a nonblank input.

### Triton Inference Server on CPU

The server needs Docker with Compose and Linux x86-64 containers. On a VPS, run these commands from a checkout of this repository.
You can skip the Python setup on the server.

```sh
docker compose up --build --wait
docker compose ps
```

The [Docker build](Dockerfile) fetches the published ONNX model through DVC and packages it with Triton.
The [model configuration](serving/config.pbtxt) runs ONNX Runtime on the CPU. The host needs no GPU, NVIDIA driver, dataset or R2 credentials.
Compose waits for `GET /v2/models/sketch/ready` to return HTTP 200.
On a CPU host, Triton may log `CudaDriverHelper has not been initialized` during startup. Check that `docker compose ps` reports `healthy`.

The server listens on the host's loopback interface. For a remote server, open an SSH tunnel on your computer and leave it running.
Replace `user@server` with your SSH login and hostname. Skip this step if Docker is running locally.

```sh
ssh -N -L 8000:127.0.0.1:8000 user@server
```

On your computer, follow [Setup](#setup) and run the client from the same Git revision as the server.

```sh
uv run sketch infer "my sketch.png" triton.url=http://127.0.0.1:8000
```

The client prepares the image locally and sends a normalized tensor to `POST /v2/models/sketch/infer`.
It converts the returned logits to probabilities and uses the [class order](configs/data/quickdraw.yaml) to print the prediction.
Only the server needs the model. Omit `triton.url` to switch back to local prediction.

Run `docker compose down` on the host to stop the server. After updating the model pointer, rerun `docker compose up --build --wait`.

## Storage

DVC uses separate public remotes for drawings (`data`) and trained weights (`models`).
For uploads, configure S3 remotes in the Git-ignored `.dvc/config.local` and keep the R2 keys in a named AWS credentials profile.
