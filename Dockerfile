# Expression check-in demo. Builds from a clean clone; runs on x86 laptops and ARM (Jetson).
#
#   CPU:  docker build -t fer-checkin:cpu .
#   GPU:  docker build -t fer-checkin:gpu --build-arg ORT="onnxruntime-gpu[cuda,cudnn]==1.32.0" .
#   ARM:  docker buildx build --platform linux/arm64 -t fer-checkin:cpu-arm64 --load .
#
# Put the exported model in deploy/ first (see README, "Get the model").
FROM python:3.12-slim-bookworm

ARG ORT=onnxruntime==1.20.1
ARG PIP_OPTS=""

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir ${PIP_OPTS} numpy==1.26.4 opencv-python==4.10.0.84 "${ORT}"

WORKDIR /app
COPY demo/checkin.py .
COPY deploy/resnet18_ferplus_fedavg_a0.5_E2_s0.onnx model/fer.onnx
COPY deploy/resnet18_ferplus_fedavg_a0.5_E2_s0.json model/fer.json

ENTRYPOINT ["python", "checkin.py", "--onnx", "model/fer.onnx"]
