FROM debian:trixie-slim AS triton
RUN apt-get update && apt-get install -y --no-install-recommends unzip

# Keep only the server and the ONNX Runtime CPU backend from NVIDIA's release.
ADD --checksum=sha256:7ceb56e00b20aa54696b686db744cc72f815de98ad75c26ca77abba635331686 \
    https://github.com/triton-inference-server/server/releases/download/v2.75.0/tritonserver-2.75.0%2Bnv26.11-cu135-cp312-manylinux_2_34-x86_64.zip /server.zip
RUN unzip -q /server.zip -d /opt 'tritonserver/bin/*' 'tritonserver/lib64/*' \
    tritonserver/LICENSE tritonserver/THIRD-PARTY-NOTICES.txt 'tritonserver/*.pdf' \
    tritonserver/backends/onnxruntime/LICENSE \
    'tritonserver/backends/onnxruntime/lib*.so*' -x '*providers_cuda*' '*providers_tensorrt*'

FROM ghcr.io/astral-sh/uv:0.12.20-python3.13-trixie-slim AS model
WORKDIR /app
COPY .dvc/config .dvc/config
COPY models/sketch.onnx.dvc models/sketch.onnx.dvc
RUN printf '[core]\n    no_scm = true\n' > .dvc/config.local \
    && uvx --from dvc==3.67.1 dvc pull -r models models/sketch.onnx.dvc
COPY serving/config.pbtxt.in fantasy_sketch_classifier/serving.py ./
RUN uv run --no-project --with onnx==1.24.0 serving.py

FROM debian:trixie-slim
# NVIDIA's prebuilt server links these libraries even when running on CPU.
ADD --checksum=sha256:d0d4ef986a44400f9db33c600ef33a985175e7cc63d805a10e1839c7a1e78f5f \
    https://developer.download.nvidia.com/compute/cuda/repos/debian13/x86_64/cuda-keyring_1.1-1_all.deb /tmp/cuda-keyring.deb
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl libnuma1 libxml2 \
    && dpkg -i /tmp/cuda-keyring.deb && apt-get update \
    && apt-get install -y --no-install-recommends cuda-cudart-13-5 cuda-cupti-13-5 libdcgm \
    && rm -rf /var/lib/apt/lists/*

COPY --from=triton /opt/tritonserver /opt/tritonserver
COPY --from=model /app/models/sketch.onnx /models/sketch/1/model.onnx
COPY --from=model /app/config.pbtxt /models/sketch/config.pbtxt
ENV LD_LIBRARY_PATH=/opt/tritonserver/lib64:/usr/local/cuda/lib64
ENV ORT_DISABLE_TELEMETRY=1
USER 1000
EXPOSE 8000
CMD ["/opt/tritonserver/bin/tritonserver", "--model-repository=/models", \
     "--pinned-memory-pool-byte-size=0", "--allow-grpc=false", "--allow-metrics=false"]
