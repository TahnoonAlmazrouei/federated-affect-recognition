"""Frozen foundation-model features.

Every face goes through a large pretrained vision model ONCE; the model is never trained and
never sent between sites. Each site then trains (and shares) only a small linear head on top.

    python -m fedfer.features --backbone dinov2_s      # extract + cache (runs do this anyway)
    python -m fedfer.features --backbone clip_b16

Backbones (downloaded once from Hugging Face the first time):
  dinov2_s  facebook/dinov2-small            self-supervised ViT-S/14, 21 M params, features 768-d
                                             ([CLS] token + mean of patch tokens, as in DINOv2's
                                             linear-probe protocol)
  clip_b16  openai/clip-vit-base-patch16     image tower of CLIP ViT-B/16, 86 M params, 512-d
  random    a small random conv net          only for testing the install (--synthetic)
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BACKBONES = {
    "dinov2_s": dict(hf="facebook/dinov2-small", kind="dinov2",
                     mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    "clip_b16": dict(hf="openai/clip-vit-base-patch16", kind="clip",
                     mean=(0.48145466, 0.4578275, 0.40821073),
                     std=(0.26862954, 0.26130258, 0.27577711)),
    "random": dict(hf=None, kind="random", mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
}
DISPLAY = {"cnn": "Small CNN (trained from scratch)", "dinov2_s": "DINOv2 ViT-S/14 + linear head",
           "clip_b16": "CLIP ViT-B/16 + linear head", "random": "Random stand-in + linear head"}
SIZE = 224


def _load_net(name: str) -> nn.Module:
    cfg = BACKBONES[name]
    # FEDFER_RANDOM_INIT=1 builds the same architecture with random weights and no download.
    # It exists only so the code paths can be tested offline; never use it for results.
    random_init = os.environ.get("FEDFER_RANDOM_INIT") == "1"
    if cfg["kind"] == "random":
        torch.manual_seed(1234)
        return nn.Sequential(nn.Conv2d(3, 32, 7, stride=4, padding=3), nn.ReLU(),
                             nn.AvgPool2d(14), nn.Flatten())  # 224 -> 56 -> 4x4 -> 512-d
    if cfg["kind"] == "dinov2":
        from transformers import AutoModel, Dinov2Config, Dinov2Model
        if random_init:
            return Dinov2Model(Dinov2Config(hidden_size=384, num_hidden_layers=2,
                                            num_attention_heads=6, patch_size=14, image_size=518))
        return AutoModel.from_pretrained(cfg["hf"])
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection
    if random_init:
        return CLIPVisionModelWithProjection(CLIPVisionConfig(
            hidden_size=768, num_hidden_layers=2, num_attention_heads=12, intermediate_size=3072,
            patch_size=16, image_size=224, projection_dim=512))
    return CLIPVisionModelWithProjection.from_pretrained(cfg["hf"])


class Backbone(nn.Module):
    """48x48 grayscale face in [0,1] -> feature vector. Frozen, eval mode."""

    def __init__(self, name: str):
        super().__init__()
        cfg = BACKBONES[name]
        self.name, self.kind = name, cfg["kind"]
        self.register_buffer("mean", torch.tensor(cfg["mean"]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cfg["std"]).view(1, 3, 1, 1))
        self.net = _load_net(name).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)

    def forward(self, x):  # x: [N,1,48,48]
        x = F.interpolate(x, size=(SIZE, SIZE), mode="bicubic", align_corners=False).clamp(0, 1)
        x = ((x.repeat(1, 3, 1, 1) if x.shape[1] == 1 else x) - self.mean) / self.std
        if self.kind == "dinov2":
            h = self.net(pixel_values=x).last_hidden_state
            return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=-1)
        if self.kind == "clip":
            return self.net(pixel_values=x).image_embeds
        return self.net(x)


@torch.no_grad()
def _extract(bb: Backbone, x_uint8: np.ndarray, device: str, flip: bool, batch: int = 256):
    from .data import _to_float
    out = []
    for i in range(0, len(x_uint8), batch):
        xb = _to_float(x_uint8[i:i + batch]).to(device)
        if flip:
            xb = xb.flip(3)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            f = bb(xb)
        out.append(f.float().cpu())
    return torch.cat(out).numpy().astype(np.float16)


def load_features(root: str, backbone: str, synthetic: bool = False, labels: str = "fer",
                  device: str | None = None) -> dict:
    """Same layout as load_fer2013, but x_* are features, plus x_train_flip (mirrored faces)."""
    from .data import load_fer2013

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tag = "synthetic" if synthetic else labels
    if os.environ.get("FEDFER_RANDOM_INIT") == "1":
        tag += "_randominit"
    os.makedirs(root, exist_ok=True)
    cache = os.path.join(root, f"features_{tag}_{backbone}.npz")
    if os.path.exists(cache):
        return dict(np.load(cache))
    data = load_fer2013(root, synthetic=synthetic, labels=labels)
    print(f"Extracting {backbone} features for {sum(len(data[f'y_{s}']) for s in ('train', 'val', 'test')):,} "
          f"faces on {device} (one time only)...", flush=True)
    t0 = time.time()
    bb = Backbone(backbone).to(device)
    out = {k: v for k, v in data.items() if k.startswith("y_") or k == "classes"}
    out["raw_face_bytes"] = np.array(data["x_train"][0].size * len(data["y_train"]))
    for split in ("train", "val", "test"):
        out[f"x_{split}"] = _extract(bb, data[f"x_{split}"], device, flip=False)
    out["x_train_flip"] = _extract(bb, data["x_train"], device, flip=True)
    np.savez(cache, **out)
    print(f"  done in {time.time() - t0:.0f}s, {out['x_train'].shape[1]}-d features -> {cache}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backbone", required=True, choices=sorted(BACKBONES))
    p.add_argument("--data", default="data")
    p.add_argument("--labels", default="fer", choices=["fer", "ferplus"])
    p.add_argument("--synthetic", action="store_true")
    args = p.parse_args()
    f = load_features(args.data, args.backbone, args.synthetic, args.labels)
    print({k: v.shape for k, v in f.items()})


if __name__ == "__main__":
    main()
