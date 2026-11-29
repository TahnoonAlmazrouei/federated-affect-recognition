"""Example-face figures for the paper (no personal photos, only the public datasets).

    python make_paper_figs.py            # writes results_v3/paper_figs/*.png

1. faces_ferplus.png   - 5 random FER+ training faces per expression, as the model sees them
2. faces_expw.png      - 5 random ExpW faces per expression, cut out and turned into 48x48 grey
3. predictions.png     - the same unseen faces (6 FER+ test + 6 ExpW) with the prediction of each
                         of the three federated models (FedAvg, alpha 0.5, seed 0): green = right

Figures 2-3 need the ExpW cache (made by fedfer.crossdata) and the trained models; any part whose
inputs are missing is skipped with a message.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join("results_v3", "paper_figs")
INK, GREEN, RED = "#14202e", "#1a7f4b", "#c0392b"
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans", "savefig.dpi": 300})

MODELS = [("Head", "results_v3/models/clip_b16_ferplus_fedavg_a0.5_E5_s0.pt"),
          ("LoRA", "results_v3/models/clip_b16_lora_ferplus_fedavg_a0.5_E1_s0.pt"),
          ("ResNet", "results_v3/models/resnet18_ferplus_fedavg_a0.5_E2_s0.pt")]


def grid(x, y, classes, title, path, per=5, seed=0):
    """One row per expression, `per` random faces each."""
    rng = np.random.default_rng(seed)
    rows = [c for c in classes if (y == c).sum() >= per]
    fig, axes = plt.subplots(len(rows), per, figsize=(per * 0.62 + 1.0, len(rows) * 0.62 + 0.35))
    for r, c in enumerate(rows):
        idx = rng.choice(np.flatnonzero(y == c), per, replace=False)
        for k, i in enumerate(idx):
            ax = axes[r, k]
            ax.imshow(x[i], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        axes[r, 0].set_ylabel(c, rotation=0, ha="right", va="center", fontsize=11, color=INK)
    fig.suptitle(title, fontsize=11, color=INK, y=0.995)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.95, bottom=0.01, wspace=0.05, hspace=0.05)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", path)


def pick(x, y, classes, wanted, seed):
    rng = np.random.default_rng(seed)
    out = []
    for c in wanted:
        hits = np.flatnonzero(y == c)
        if len(hits):
            out.append(int(rng.choice(hits)))
    return x[out], y[out]


def predict_all(faces):
    import torch
    from fedfer.export_onnx import Deployable
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xb = torch.from_numpy(faces).float().div(255).unsqueeze(1).to(dev)
    preds = {}
    for name, path in MODELS:
        if not os.path.exists(path):
            print("missing model", path)
            return None
        m = Deployable(path).eval().to(dev)
        with torch.no_grad():
            logits = m(xb).float().cpu() / m.ckpt.get("temperature", 1.0)
        p = logits.softmax(1)
        cls = m.ckpt["classes"]
        preds[name] = [(cls[int(i)], float(v)) for v, i in zip(*p.max(1))]
        del m
    return preds


def prediction_figure(sets, path):
    """sets: list of (row title, faces, true labels)."""
    allfaces = np.concatenate([f for _, f, _ in sets])
    preds = predict_all(allfaces)
    if preds is None:
        return
    ncol = max(len(f) for _, f, _ in sets)
    fig, axes = plt.subplots(len(sets), ncol, figsize=(ncol * 1.25 + 0.4, len(sets) * 2.05))
    axes = np.atleast_2d(axes)
    j = 0
    for r, (title, faces, ys) in enumerate(sets):
        for k in range(ncol):
            ax = axes[r, k]
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if k >= len(faces):
                ax.axis("off")
                continue
            ax.imshow(faces[k], cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"true: {ys[k]}", fontsize=9.5, color=INK, pad=3)
            lines = []
            for n, (name, _) in enumerate(MODELS):
                lab, conf = preds[name][j]
                ok = lab == ys[k]
                ax.text(0.5, -0.08 - 0.17 * n, f"{name}: {lab} {conf * 100:.0f}%",
                        transform=ax.transAxes, ha="center", va="top", fontsize=8.5,
                        color=GREEN if ok else RED, fontweight="bold" if ok else "normal")
            j += 1
        axes[r, 0].set_ylabel(title, fontsize=10.5, color=INK, labelpad=6)
    fig.subplots_adjust(left=0.06, right=0.995, top=0.93, bottom=0.17, wspace=0.12, hspace=0.95)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", path)


def main():
    os.makedirs(OUT, exist_ok=True)
    sys.path.insert(0, ".")
    from fedfer import data
    d = data.load_fer2013("data", labels="ferplus")
    classes = [str(c) for c in d["classes"]]
    ytr = np.array([classes[i] for i in d["y_train"]])
    yte = np.array([classes[i] for i in d["y_test"]])
    grid(d["x_train"], ytr, classes, "FER+ training faces (48×48 grey)",
         os.path.join(OUT, "faces_ferplus.png"))

    sets = [("FER+ test", *pick(d["x_test"], yte, classes,
                                ["happy", "neutral", "sad", "surprise", "angry", "fear"], 1))]
    cache = os.path.join("data", "ExpW", "fedfer_expw_cache.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        ex, ey = z["x"], z["y"].astype(str)
        grid(ex, ey, [c for c in classes if c in set(ey)],
             "ExpW faces as the model sees them (48×48 grey)",
             os.path.join(OUT, "faces_expw.png"))
        sets.append(("ExpW (unseen)", *pick(ex, ey, classes,
                                             ["happy", "neutral", "sad", "surprise", "angry",
                                              "fear"], 2)))
    else:
        print("no ExpW cache, skipping the ExpW figure")
    prediction_figure(sets, os.path.join(OUT, "predictions.png"))


if __name__ == "__main__":
    main()
