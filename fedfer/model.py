"""Models. Every model takes faces as [N,C,H,W] floats in [0,1] (C = 1 grey or 3 colour) and
exposes .features(x) -> embedding and .classifier (the final nn.Linear), so personalization and
export work the same way for all of them.

  cnn             small CNN trained from scratch (the first version's model, kept as a reference)
  resnet18        ImageNet-pretrained ResNet-18, fully fine-tuned; the whole model travels
  clip_b16        linear head on FROZEN CLIP ViT-B/16 features (features cached; see features.py)
  dinov2_s        linear head on frozen DINOv2 ViT-S/14 features
  clip_b16_lora   CLIP ViT-B/16 image tower with LoRA adapters (rank 8) on every attention
                  layer + a linear head; only the adapters and the head are trained and travel

What travels in federated training is model.shared_keys(): every trainable parameter plus the
floating-point buffers that change during training (BatchNorm running statistics).
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)

# Training defaults per model (optimizer, learning rate, batch size, input size, rounds, local
# epochs). run_all.py uses these; every run can override them on the command line.
DEFAULTS = {
    "cnn":           dict(opt="sgd",   lr=0.03,  batch=64, size=48,  rounds=30, local_epochs=5),
    "resnet18":      dict(opt="sgd",   lr=0.01,  batch=64, size=112, rounds=30, local_epochs=2),
    "clip_b16":      dict(opt="sgd",   lr=0.03,  batch=64, size=224, rounds=30, local_epochs=5),
    "dinov2_s":      dict(opt="sgd",   lr=0.03,  batch=64, size=224, rounds=30, local_epochs=5),
    "clip_b16_lora": dict(opt="adamw", lr=5e-4,  batch=32, size=224, rounds=15, local_epochs=1),
    "random":        dict(opt="sgd",   lr=0.03,  batch=64, size=224, rounds=30, local_epochs=5),
}
FEATURE_MODELS = {"clip_b16", "dinov2_s", "random"}   # trained on cached features, not images


def random_init() -> bool:
    """FEDFER_RANDOM_INIT=1: build every architecture with random weights and no download.
    Only for testing the code offline; never for results."""
    return os.environ.get("FEDFER_RANDOM_INIT") == "1"


class _Prep(nn.Module):
    """Resize to the model's input size, make 3 channels, normalise."""

    def __init__(self, size, mean, std):
        super().__init__()
        self.size = size
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        if x.shape[-1] != self.size or x.shape[-2] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear",
                              align_corners=False).clamp(0, 1)
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return (x - self.mean) / self.std


# --------------------------------------------------------------------------- small CNN
def _block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.GroupNorm(8, c_out),
                         nn.ReLU(inplace=True), nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    """4 conv blocks (32-64-128-256) + GroupNorm -> global average pool -> linear."""

    def __init__(self, n_classes: int = 7, in_ch: int = 1):
        super().__init__()
        self.in_ch = in_ch
        self.body = nn.Sequential(_block(in_ch, 32), _block(32, 64), _block(64, 128),
                                  _block(128, 256))
        self.classifier = nn.Linear(256, n_classes)

    def features(self, x):
        if x.shape[1] != self.in_ch:
            x = x.mean(1, keepdim=True) if self.in_ch == 1 else x.repeat(1, 3, 1, 1)
        return self.body((x - 0.5) / 0.5).mean(dim=(2, 3))

    def forward(self, x):
        return self.classifier(self.features(x))


# --------------------------------------------------------------------------- ResNet-18
class ResNet18(nn.Module):
    """ImageNet-pretrained ResNet-18 (torchvision), every layer fine-tuned."""

    def __init__(self, n_classes: int = 7, size: int = 112):
        super().__init__()
        import torchvision
        weights = None if random_init() else torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        net = torchvision.models.resnet18(weights=weights)
        self.prep = _Prep(size, IMAGENET_MEAN, IMAGENET_STD)
        self.body = nn.Sequential(*list(net.children())[:-1])     # up to global average pool
        self.classifier = nn.Linear(512, n_classes)

    def features(self, x):
        return self.body(self.prep(x)).flatten(1)

    def forward(self, x):
        return self.classifier(self.features(x))


# --------------------------------------------------------------------------- CLIP + LoRA
class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x, with W frozen and only A, B trained (Hu et al., 2022)."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))   # starts as a no-op
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.lora_a.t() @ self.lora_b.t()) * self.scale


class ClipLoRA(nn.Module):
    """CLIP ViT-B/16 image tower, frozen, with LoRA on the query and value projections of all
    12 attention layers, plus a linear head on CLIP's 512-d image embedding."""

    def __init__(self, n_classes: int = 7, size: int = 224, r: int = 8):
        super().__init__()
        from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection
        if random_init():
            net = CLIPVisionModelWithProjection(CLIPVisionConfig(
                hidden_size=768, num_hidden_layers=2, num_attention_heads=12,
                intermediate_size=3072, patch_size=16, image_size=224, projection_dim=512))
        else:
            net = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch16")
        for p in net.parameters():
            p.requires_grad_(False)
        for layer in net.vision_model.encoder.layers:
            layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, r)
            layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, r)
        self.net = net
        self.prep = _Prep(size, CLIP_MEAN, CLIP_STD)
        self.classifier = nn.Linear(512, n_classes)

    def features(self, x):
        x = self.prep(x)
        return self.net(pixel_values=x, interpolate_pos_encoding=x.shape[-1] != 224).image_embeds

    def forward(self, x):
        return self.classifier(self.features(x))


# --------------------------------------------------------------------------- head on features
class Head(nn.Module):
    """Linear classifier on standardised frozen features (a federated linear probe)."""

    def __init__(self, in_dim: int, n_classes: int = 7):
        super().__init__()
        self.classifier = nn.Linear(in_dim, n_classes)

    def features(self, x):  # x: [N,D] or [N,2,D] (original + mirrored) -> the original view
        return x[:, 0] if x.dim() == 3 else x

    def forward(self, x):
        return self.classifier(self.features(x))


# --------------------------------------------------------------------------- helpers
def make_model(arch: str, n_classes: int = 7, in_dim: int | None = None,
               size: int | None = None, in_ch: int = 1) -> nn.Module:
    size = size or DEFAULTS.get(arch, {}).get("size", 224)
    if arch == "cnn":
        return SmallCNN(n_classes, in_ch)
    if arch == "resnet18":
        return ResNet18(n_classes, size)
    if arch == "clip_b16_lora":
        return ClipLoRA(n_classes, size)
    return Head(in_dim, n_classes)


def shared_keys(model: nn.Module) -> list[str]:
    """Names in state_dict() that travel: trainable parameters + float buffers (BN stats)."""
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    keys = []
    for n, t in model.state_dict().items():
        if n in trainable:
            keys.append(n)
        elif n not in dict(model.named_parameters()) and t.is_floating_point():
            keys.append(n)   # e.g. BatchNorm running_mean / running_var
    return keys


def n_params(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def shared_numel(model: nn.Module) -> int:
    sd = model.state_dict()
    return sum(sd[k].numel() for k in shared_keys(model))


def model_mb(model: nn.Module, bytes_per_value: int = 4) -> float:
    """Size of what one site sends (or receives) per round."""
    return shared_numel(model) * bytes_per_value / 1e6


if __name__ == "__main__":
    os.environ.setdefault("FEDFER_RANDOM_INIT", "1")
    for arch in ("cnn", "resnet18", "clip_b16_lora"):
        m = make_model(arch, 8)
        print(f"{arch}: trainable {n_params(m):,} | travels {shared_numel(m):,} values = "
              f"{model_mb(m):.2f} MB/round/site | total {n_params(m, False):,}")
    print("head 512-d:", n_params(Head(512, 8)))
