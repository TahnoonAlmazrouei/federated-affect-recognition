"""Export a trained model to ONNX for the check-in demo (laptop or Jetson).

    python -m fedfer.export_onnx --model results_v3/models/clip_b16_lora_ferplus_fedavg_a0.5_E1_s0.pt
    python -m fedfer.export_onnx --model results_v3/models/resnet18_ferplus_fedavg_a0.5_E2_s0.pt
    python -m fedfer.export_onnx --model results_v3/models/clip_b16_ferplus_fedavg_a0.5_E5_s0.pt

Writes <name>.onnx and <name>.json (class names, temperature, "not sure" threshold, input
format) to deploy/. Every graph takes a 48x48 grayscale face in [0,1], the same format the
models were trained on, and returns one logit per class. Resizing to the model's own input
size happens inside the graph. For a linear-head model the graph holds the frozen backbone +
feature scaling + head. The script checks the ONNX output against PyTorch and times it.
"""
import argparse
import inspect
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from .engine import load_trained
from .model import FEATURE_MODELS


class Deployable(nn.Module):
    """Face [N,1,48,48] in [0,1] -> logits, for every model type."""

    def __init__(self, path: str):
        super().__init__()
        self.clf, self.ckpt = load_trained(path)
        self.clf.eval()
        self.arch = self.clf.arch
        self.backbone = None
        if self.arch in FEATURE_MODELS:
            from .features import Backbone
            self.backbone = Backbone(self.arch).eval()
            self.register_buffer("mean", torch.tensor(self.ckpt["feat_mean"], dtype=torch.float32))
            self.register_buffer("std", torch.tensor(self.ckpt["feat_std"], dtype=torch.float32))

    def forward(self, x):
        if self.backbone is None:
            return self.clf(x)
        f = self.backbone(x).float()
        return self.clf((f - self.mean) / self.std)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="a .pt file from results_v3/models/")
    p.add_argument("--out", default="deploy")
    args = p.parse_args()

    model = Deployable(args.model).eval()
    ckpt = model.ckpt
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, os.path.splitext(os.path.basename(args.model))[0])
    dummy = torch.rand(1, 1, 48, 48)

    kwargs = dict(input_names=["face"], output_names=["logits"], opset_version=17,
                  dynamic_axes={"face": {0: "n"}, "logits": {0: "n"}})
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False  # the classic exporter handles these models reliably
    with torch.no_grad():
        torch.onnx.export(model, dummy, stem + ".onnx", **kwargs)
    with open(stem + ".json", "w") as f:
        json.dump(dict(name=ckpt["name"], arch=model.arch, classes=ckpt["classes"],
                       temperature=ckpt["temperature"], tau=ckpt["tau"],
                       input=dict(size=48, channels=1, range=[0, 1])), f, indent=1)

    import onnxruntime as ort
    sess = ort.InferenceSession(stem + ".onnx", providers=["CPUExecutionProvider"])
    x = torch.rand(4, 1, 48, 48)
    with torch.no_grad():
        ref = model(x).numpy()
    got = sess.run(None, {"face": x.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    one = x[:1].numpy()
    for _ in range(3):
        sess.run(None, {"face": one})
    t0, n = time.time(), 20
    for _ in range(n):
        sess.run(None, {"face": one})
    ms = (time.time() - t0) / n * 1000
    size = os.path.getsize(stem + ".onnx") / 1e6
    print(f"Wrote {stem}.onnx ({size:.1f} MB) and {stem}.json")
    print(f"ONNX vs PyTorch max difference: {diff:.2e} ({'OK' if diff < 1e-3 else 'CHECK'})")
    print(f"CPU speed on this machine: {ms:.1f} ms per face ({1000 / ms:.0f} faces/s)")
    print(f"Classes: {', '.join(ckpt['classes'])}")


if __name__ == "__main__":
    main()
