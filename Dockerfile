FROM python:3.12-slim-bookworm

# Which ONNX Runtime, and extra pip options (e.g. install offline from the wheelhouse)
ARG ORT=onnxruntime==1.20.1
ARG PIP_OPTS=""

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# The wheels folder is mounted only while this command runs, so it adds nothing to the image
RUN --mount=type=bind,source=wheels,target=/wheels \
    pip install --no-cache-dir ${PIP_OPTS} numpy==1.26.4 opencv-python==4.10.0.84 "${ORT}"

WORKDIR /app
COPY demo/checkin.py .
COPY deploy/resnet18_ferplus_fedavg_a0.5_E2_s0.onnx model/fer.onnx
COPY deploy/resnet18_ferplus_fedavg_a0.5_E2_s0.json model/fer.json
ENTRYPOINT ["python", "checkin.py", "--onnx", "model/fer.onnx"]
