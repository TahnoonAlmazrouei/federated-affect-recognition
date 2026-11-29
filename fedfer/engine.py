"""Shared training / evaluation code used by every setting."""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from .data import Federation, apply_shift, build_federation, load_fer2013
from .model import DEFAULTS, FEATURE_MODELS, make_model, model_mb, n_params, shared_keys

RUN_DIR, MODEL_DIR = "runs", "models"
BIG_MODELS = {"resnet18", "clip_b16_lora"}   # trained in bfloat16 mixed precision on the GPU


# --------------------------------------------------------------------------- basics
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def amp(model):
    """bfloat16 autocast for the big models on the GPU; plain float32 otherwise."""
    on = getattr(model, "arch", "") in BIG_MODELS and next(model.parameters()).is_cuda
    return torch.autocast("cuda", dtype=torch.bfloat16) if on else contextlib.nullcontext()


def cosine_lr(t: int, total: int, lr0: float) -> float:
    """Same schedule for centralized epochs and federated rounds."""
    lr_min = lr0 * 0.02
    return lr_min + 0.5 * (lr0 - lr_min) * (1 + math.cos(math.pi * t / max(total, 1)))


def augment(x: torch.Tensor) -> torch.Tensor:
    """Images: random horizontal flip and a whole-pixel shift of up to ~8% of the width.
    Features [n,2,D]: pick the original or the mirrored face's features at random."""
    n = x.shape[0]
    if x.dim() == 3:
        view = torch.randint(0, x.shape[1], (n,), device=x.device)
        return x[torch.arange(n, device=x.device), view]
    if x.dim() != 4:
        return x
    s = max(1, round(0.08 * x.shape[3]))
    flip = (torch.rand(n, device=x.device) < 0.5).float() * 2 - 1
    tx = torch.randint(-s, s + 1, (n,), device=x.device).float() * (2.0 / x.shape[3])
    ty = torch.randint(-s, s + 1, (n,), device=x.device).float() * (2.0 / x.shape[2])
    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0], theta[:, 1, 1], theta[:, 0, 2], theta[:, 1, 2] = flip, 1.0, tx, ty
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="nearest", padding_mode="zeros", align_corners=False)


def make_optimizer(params, name: str, lr: float):
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
    return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)


def train_epochs(model, x, y, epochs: int, lr: float, class_w, batch: int = 64,
                 opt: str = "sgd", prox_mu: float = 0.0, prox_ref=None) -> float:
    """Train the model's trainable parameters on one dataset (already on the device).
    Returns the mean loss.

    prox_mu > 0 adds FedProx's proximal term (Li et al., 2020): mu/2 * ||w - w_global||^2 over
    the trainable parameters, which keeps a site's model from drifting too far."""
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = make_optimizer(params, opt, lr)
    model.train()
    n, total, steps = x.shape[0], 0.0, 0
    for _ in range(epochs):
        perm = torch.randperm(n, device=x.device)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            if idx.numel() < 2:
                continue
            with amp(model):
                logits = model(augment(x[idx]))
            loss = F.cross_entropy(logits.float(), y[idx], weight=class_w)
            if prox_mu > 0:
                loss = loss + 0.5 * prox_mu * sum(((p - r) ** 2).sum()
                                                  for p, r in zip(params, prox_ref))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            optimizer.step()
            total += loss.item()
            steps += 1
    return total / max(steps, 1)


@torch.no_grad()
def predict(model, x, batch: int | None = None) -> torch.Tensor:
    model.eval()
    batch = batch or (128 if getattr(model, "arch", "") in BIG_MODELS else 1024)
    out = []
    for i in range(0, x.shape[0], batch):
        with amp(model):
            out.append(model(x[i:i + batch]).float())
    return torch.cat(out).cpu()


@torch.no_grad()
def embed(model, x, batch: int | None = None) -> torch.Tensor:
    model.eval()
    batch = batch or (128 if getattr(model, "arch", "") in BIG_MODELS else 1024)
    out = []
    for i in range(0, x.shape[0], batch):
        with amp(model):
            out.append(model.features(x[i:i + batch]).float())
    return torch.cat(out)


# --------------------------------------------------------------------------- metrics
def confusion(pred: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    return cm


def _f1_from_cm(cm):
    tp = np.diag(cm).astype(np.float64)
    recall = tp / np.maximum(cm.sum(1), 1)
    precision = tp / np.maximum(cm.sum(0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return recall, f1


def ece_score(conf: np.ndarray, correct: np.ndarray, bins: int = 15):
    """Expected calibration error and the per-bin points for a reliability diagram."""
    edges = np.linspace(0, 1, bins + 1)
    ece, points = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
            points.append([float(conf[m].mean()), float(correct[m].mean()), int(m.sum())])
    return float(ece), points


def basic_metrics(logits: torch.Tensor, y: torch.Tensor) -> dict:
    y_np = y.cpu().numpy()
    k = logits.shape[1]
    pred = logits.argmax(1).numpy()
    cm = confusion(pred, y_np, k)
    recall, f1 = _f1_from_cm(cm)
    return dict(acc=float((pred == y_np).mean()), macro_f1=float(f1.mean()),
                recall=recall.tolist(), f1=f1.tolist(), cm=cm.tolist())


def bootstrap_ci(logits: torch.Tensor, y: torch.Tensor, n: int = 1000, seed: int = 0) -> dict:
    """95% confidence intervals for accuracy and macro-F1 from resampling the test set."""
    rng = np.random.default_rng(seed)
    y_np, pred = y.cpu().numpy(), logits.argmax(1).numpy()
    k, accs, f1s = logits.shape[1], [], []
    for _ in range(n):
        i = rng.integers(0, len(y_np), len(y_np))
        cm = confusion(pred[i], y_np[i], k)
        accs.append((pred[i] == y_np[i]).mean())
        f1s.append(_f1_from_cm(cm)[1].mean())
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]  # noqa: E731
    return dict(acc=q(accs), macro_f1=q(f1s))


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Area under the ROC curve (rank formula, ties get the average rank)."""
    scores = np.concatenate([pos, neg])
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    start = np.cumsum(counts) - counts
    ranks = (start + (counts + 1) / 2.0)[inv]
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def mia_score(logits: torch.Tensor, y: torch.Tensor) -> np.ndarray:
    """Membership score = how much the true class beats all others, in float64:
    logit_y - logsumexp(other logits). The loss is a decreasing function of this
    (loss = softplus(-score)), so the ranking is the same, but it does not saturate: a float32
    loss is exactly 0 for every very confident face, which ties members with non-members and
    makes true-positive rates at low false-positive rates meaningless (Carlini et al., 2022)."""
    z = logits.double().cpu()
    y = y.cpu().long()
    true = z.gather(1, y[:, None])[:, 0]
    other = z.scatter(1, y[:, None], float("-inf"))
    return (true - torch.logsumexp(other, 1)).numpy()


def mia_eval(mem_logits, mem_y, non_logits, non_y) -> dict:
    """Loss-threshold membership inference (Yeom et al., 2018), scored without saturation."""
    s_mem, s_non = mia_score(mem_logits, mem_y), mia_score(non_logits, non_y)
    loss_mem = F.cross_entropy(mem_logits.float().cpu(), mem_y.cpu(), reduction="none").numpy()
    loss_non = F.cross_entropy(non_logits.float().cpu(), non_y.cpu(), reduction="none").numpy()
    return dict(auc=auc(s_mem, s_non),
                tpr_at_1pct_fpr=tpr_at_fpr(s_mem, s_non, 0.01),
                tpr_at_01pct_fpr=tpr_at_fpr(s_mem, s_non, 0.001),
                score="logit margin (float64)",
                train_loss=float(loss_mem.mean()), test_loss=float(loss_non.mean()),
                train_acc=float((mem_logits.argmax(1).cpu() == mem_y.cpu()).float().mean()))


def mia_members(members_x, members_y, n: int, seed: int):
    """The fixed random subset of training faces the attack is scored on."""
    g = torch.Generator().manual_seed(seed)
    m = min(n, members_x.shape[0])
    idx = torch.randperm(members_x.shape[0], generator=g)[:m].to(members_x.device)
    return members_x[idx], members_y[idx]


def tpr_at_fpr(pos: np.ndarray, neg: np.ndarray, fpr: float) -> float:
    """Share of members caught when only `fpr` of non-members are falsely flagged
    (the low-false-positive view of membership inference, Carlini et al., 2022)."""
    thr = np.quantile(neg, 1 - fpr)
    return float((pos > thr).mean())


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    """Temperature scaling (Guo et al., 2017): one number, fitted on the public set."""
    y = y.cpu()
    grid = np.linspace(0.5, 5.0, 91)
    nll = [F.cross_entropy(logits / t, y).item() for t in grid]
    return float(grid[int(np.argmin(nll))])


def pick_threshold(conf: np.ndarray, correct: np.ndarray, target: float = 0.80) -> float:
    """Smallest confidence threshold whose accepted answers reach `target` accuracy (on val)."""
    for tau in np.arange(0.0, 0.99, 0.01):
        keep = conf >= tau
        if keep.mean() >= 0.05 and correct[keep].mean() >= target:
            return float(tau)
    return float(np.median(conf))  # target not reachable: answer the more confident half


def site_test_x(fed: Federation, k: int):
    return apply_shift(fed.test_raw, k) if fed.meta.get("shift") else fed.test_raw


# --------------------------------------------------------------------------- final evaluation
def final_eval(model, fed: Federation, members_x, members_y, seed: int = 0) -> dict:
    """Everything reported in the paper tables. The private test set is touched only here."""
    val_logits, test_logits = predict(model, fed.val_x), predict(model, fed.test_x)
    y_val, y_test = fed.val_y.cpu(), fed.test_y.cpu()
    out = dict(val=basic_metrics(val_logits, y_val), test=basic_metrics(test_logits, y_test))
    out["val"].pop("cm")
    out["test"]["ci95"] = bootstrap_ci(test_logits, y_test, seed=seed)

    # ---- confidence: calibration + "not sure" (both fitted on the public set only)
    T = fit_temperature(val_logits, y_val)

    def conf_correct(logits, y, temp):
        p = F.softmax(logits / temp, 1)
        c, pred = p.max(1)
        return c.numpy(), (pred == y).numpy().astype(np.float64)

    c_raw, ok = conf_correct(test_logits, y_test, 1.0)
    c_cal, _ = conf_correct(test_logits, y_test, T)
    cv, okv = conf_correct(val_logits, y_val, T)
    tau = pick_threshold(cv, okv)
    keep = c_cal >= tau
    ece_raw, _ = ece_score(c_raw, ok)
    ece_cal, rel = ece_score(c_cal, ok)
    curve = []
    for t in np.arange(0.0, 0.96, 0.05):
        k = c_cal >= t
        if k.any():
            curve.append([float(t), float(k.mean()), float(ok[k].mean())])
    out["confidence"] = dict(temperature=T, ece_raw=ece_raw, ece_calibrated=ece_cal,
                             reliability=rel, tau=tau, coverage=float(keep.mean()),
                             selective_acc=float(ok[keep].mean()) if keep.any() else None,
                             risk_coverage=curve)

    # ---- fairness across sites: the SAME model, judged on each site's own emotion mix
    site_acc, base_recall = [], np.array(out["test"]["recall"])
    for k in range(fed.n_sites):
        recall = (np.array(basic_metrics(predict(model, site_test_x(fed, k)), y_test)["recall"])
                  if fed.meta.get("shift") else base_recall)
        site_acc.append(float((fed.site_label_mix[k] * recall).sum()))
    out["sites"] = dict(acc=site_acc, worst=float(min(site_acc)), best=float(max(site_acc)),
                        gap=float(max(site_acc) - min(site_acc)), std=float(np.std(site_acc)),
                        mean=float(np.mean(site_acc)))

    # ---- privacy risk: loss-threshold membership inference (Yeom et al., 2018)
    mx, my = mia_members(members_x, members_y, len(y_test), seed)
    out["mia"] = mia_eval(predict(model, mx), my, test_logits, y_test)
    return out


def personalize_eval(model, fed: Federation, epochs: int = 30, lr: float = 1e-3,
                     batch: int = 64) -> dict:
    """Personalization: each site copies the shared model and fine-tunes only its final layer
    on its own data (no class weights, so it learns its own emotion mix). Scored like the
    fairness metric: accuracy on the site's own emotion mix. Cheap: the backbone runs once."""
    device = next(model.parameters()).device
    y_test = fed.test_y.cpu()
    acc = []
    for k in range(fed.n_sites):
        f_test = embed(model, site_test_x(fed, k))
        f_site, y_site = embed(model, fed.site_x[k]), fed.site_y[k]
        head = copy.deepcopy(model.classifier).float().to(device)
        for p in head.parameters():
            p.requires_grad_(True)
        opt = torch.optim.Adam(head.parameters(), lr=lr)
        n = f_site.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(n, device=device)
            for i in range(0, n, batch):
                j = perm[i:i + batch]
                loss = F.cross_entropy(head(f_site[j]), y_site[j])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            recall = np.array(basic_metrics(head(f_test).cpu(), y_test)["recall"])
        acc.append(float((fed.site_label_mix[k] * recall).sum()))
    return dict(acc=acc, worst=float(min(acc)), best=float(max(acc)),
                gap=float(max(acc) - min(acc)), mean=float(np.mean(acc)), epochs=epochs)


# --------------------------------------------------------------------------- I/O
def base_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--data", default="data", help="folder with the dataset (see README)")
    p.add_argument("--out", default="results_v3", help="output folder")
    p.add_argument("--synthetic", action="store_true", help="fake data, only to test the install")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sites", type=int, default=5)
    p.add_argument("--alpha", type=float, default=0.5, help="Dirichlet label skew (small = skewed)")
    p.add_argument("--shift", action="store_true",
                   help="optional extension: give each site its own capture condition")
    p.add_argument("--rounds", type=int, default=None,
                   help="federated rounds, or epochs for centralized / local-only")
    p.add_argument("--lr", type=float, default=None, help="default depends on the model")
    p.add_argument("--batch", type=int, default=None, help="default depends on the model")
    p.add_argument("--size", type=int, default=None, help="input size; default per model")
    p.add_argument("--backbone", default="cnn",
                   help="cnn | resnet18 | clip_b16_lora (trained on images); clip_b16 | dinov2_s "
                        "(linear head on frozen features); random (test stand-in)")
    p.add_argument("--labels", default="fer", choices=["fer", "ferplus", "ferplus7"],
                   help="fer = original FER2013; ferplus = FER+ standard 8-class benchmark")
    p.add_argument("--personalize", type=int, default=30,
                   help="epochs of per-site head fine-tuning for the personalization metric "
                        "(0 = skip)")
    return p


def resolve(args):
    """Fill model-dependent defaults (learning rate, batch, input size, rounds)."""
    d = DEFAULTS.get(args.backbone, DEFAULTS["cnn"])
    args.opt = d["opt"]
    args.lr = args.lr if args.lr is not None else d["lr"]
    args.batch = args.batch if args.batch is not None else d["batch"]
    args.size = args.size if args.size is not None else d["size"]
    args.rounds = args.rounds if args.rounds is not None else d["rounds"]
    return args


def make_federation(args) -> Federation:
    if args.backbone in FEATURE_MODELS:
        from .features import load_features
        data = load_features(args.data, args.backbone, args.synthetic, args.labels)
    else:
        data = load_fer2013(args.data, synthetic=args.synthetic, labels=args.labels)
    fed = build_federation(data, n_sites=args.sites, alpha=args.alpha, seed=args.seed,
                           shift=args.shift, device=get_device())
    in_ch = fed.site_x[0].shape[1] if fed.site_x[0].dim() == 4 else 1
    fed.meta.update(arch=args.backbone, labels=args.labels, size=args.size, in_ch=int(in_ch))
    return fed


def new_model(fed: Federation):
    m = make_model(fed.meta["arch"], fed.n_classes, fed.meta.get("in_dim"),
                   fed.meta.get("size"), fed.meta.get("in_ch", 1)).to(get_device())
    m.arch = fed.meta["arch"]
    return m


def shared_state(model) -> dict:
    sd = model.state_dict()
    return {k: sd[k].detach().clone() for k in shared_keys(model)}


def run_prefix(args) -> str:
    """CNN runs on FER2013 keep their original names; other models / label sets get a prefix."""
    pre = "" if args.backbone == "cnn" else f"{args.backbone}_"
    return pre + ("" if args.labels == "fer" else f"{args.labels}_")


def record_base(args, fed: Federation, model, method: str, **extra) -> dict:
    meta = {k: v for k, v in fed.meta.items() if k not in ("feat_mean", "feat_std")}
    return dict(method=method, model=args.backbone, labels=args.labels, seed=args.seed,
                alpha=args.alpha, rounds=args.rounds, lr=args.lr, batch=args.batch,
                opt=args.opt, size=args.size, classes=fed.classes,
                n_params=n_params(model), model_mb=model_mb(model), data=meta,
                site_label_mix=fed.site_label_mix.tolist(), **extra)


def fmt_alpha(a: float) -> str:
    return f"{a:g}"


def save_run(out_dir: str, name: str, record: dict, model=None, fed: Federation = None):
    os.makedirs(os.path.join(out_dir, RUN_DIR), exist_ok=True)
    with open(os.path.join(out_dir, RUN_DIR, name + ".json"), "w") as f:
        json.dump(record, f, indent=1)
    if model is not None:
        os.makedirs(os.path.join(out_dir, MODEL_DIR), exist_ok=True)
        conf = record["final"]["confidence"]
        # only what was trained is saved; frozen pretrained weights are re-downloaded on load
        torch.save(dict(state_dict={k: v.cpu() for k, v in shared_state(model).items()},
                        temperature=conf["temperature"], tau=conf["tau"],
                        classes=fed.classes if fed else None, name=name, arch=record["model"],
                        in_dim=fed.meta.get("in_dim") if fed else None,
                        size=fed.meta.get("size") if fed else None,
                        in_ch=fed.meta.get("in_ch", 1) if fed else 1,
                        feat_mean=fed.meta.get("feat_mean") if fed else None,
                        feat_std=fed.meta.get("feat_std") if fed else None),
                   os.path.join(out_dir, MODEL_DIR, name + ".pt"))


def load_trained(path: str, map_location="cpu"):
    """Rebuild a saved model: the architecture (with its pretrained frozen weights) + the
    trained parts from the checkpoint."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    arch = ckpt.get("arch") or "cnn"
    classes = ckpt.get("classes") or ["angry", "disgust", "fear", "happy", "sad", "surprise",
                                      "neutral"]
    m = make_model(arch, len(classes), ckpt.get("in_dim"), ckpt.get("size"),
                   ckpt.get("in_ch", 1))
    m.load_state_dict(ckpt["state_dict"], strict=False)
    m.arch = arch
    return m, ckpt


def run_exists(out_dir: str, name: str) -> bool:
    return os.path.exists(os.path.join(out_dir, RUN_DIR, name + ".json"))


def summary_line(name: str, final: dict, secs: float) -> str:
    ci = final["test"].get("ci95", {}).get("macro_f1")
    ci_txt = f" [{ci[0]:.3f}-{ci[1]:.3f}]" if ci else ""
    return (f"[{name}] test macro-F1 {final['test']['macro_f1']:.3f}{ci_txt} | acc "
            f"{final['test']['acc']:.3f} | ECE {final['confidence']['ece_calibrated']:.3f} | "
            f"worst-site acc {final['sites']['worst']:.3f} | MIA AUC {final['mia']['auc']:.3f} | "
            f"{secs:.0f}s")
