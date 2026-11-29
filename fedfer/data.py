"""Data: load FER2013 (optionally with the cleaner FER+ labels), split it across simulated
sites, and build the federation for either raw images (CNN) or foundation-model features.

Splits (fixed, never mixed):
  train -> the 5 sites (private; never leaves a site in the federated runs)
  val   -> PublicTest: a small public set the server may hold (round selection,
           temperature scaling, the "not sure" threshold, class weights, feature scaling)
  test  -> PrivateTest: used once, at the end
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

CLASSES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]   # FER2013 order
N_CLASSES = len(CLASSES)
# FER+ standard benchmark: 8 classes, majority vote of 10 annotators (Barsoum et al., 2016)
FERPLUS8_CLASSES = ["neutral", "happy", "surprise", "sad", "angry", "disgust", "fear", "contempt"]
IMG = 48
SPLIT_SEED = 2013  # only used to split the Kaggle folder version's test set 50/50
USAGE = (("train", "Training"), ("val", "PublicTest"), ("test", "PrivateTest"))

# FER+ column order -> FER2013 class index for the 7-class variant
FERPLUS_COLS = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear",
                "contempt", "unknown", "NF"]
FERPLUS_TO_OURS = {0: 6, 1: 3, 2: 5, 3: 4, 4: 0, 5: 1, 6: 2}
LABEL_SETS = {"fer": CLASSES, "ferplus": FERPLUS8_CLASSES, "ferplus7": CLASSES}


# --------------------------------------------------------------------------- loading
def _find_csv(root: str):
    for name in ("fer2013.csv", "icml_face_data.csv"):
        for sub in ("", "fer2013"):
            p = os.path.join(root, sub, name)
            if os.path.exists(p):
                return p
    return None


def _load_csv(path: str) -> dict:
    """fer2013.csv (emotion,pixels,Usage) or icml_face_data.csv (emotion, Usage, pixels)."""
    xs = {k: [] for _, k in USAGE}
    ys = {k: [] for _, k in USAGE}
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip().lower() for h in next(reader)]
        i_e, i_p, i_u = header.index("emotion"), header.index("pixels"), header.index("usage")
        for row in reader:
            usage = row[i_u].strip()
            xs[usage].append(np.array(row[i_p].split(), dtype=np.uint8).reshape(IMG, IMG))
            ys[usage].append(int(row[i_e]))
    out = {}
    for name, key in USAGE:
        out[f"x_{name}"] = np.stack(xs[key])
        out[f"y_{name}"] = np.array(ys[key], dtype=np.int64)
    return out


def _apply_ferplus(data: dict, path: str, n_classes: int = 8) -> dict:
    """Replace the original labels with the FER+ majority vote of 10 annotators
    (Barsoum et al., 2016). n_classes=8: the standard FER+ benchmark (neutral, happy, surprise,
    sad, angry, disgust, fear, contempt). n_classes=7: contempt dropped, FER2013 class order.
    Images FER+ removed (no file name), whose majority is unknown or not-a-face, or with a tie
    for the top vote, are dropped."""
    votes = {k: [] for _, k in USAGE}
    named = {k: [] for _, k in USAGE}
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        low = [h.lower() for h in header]
        i_u = low.index("usage")
        i_n = low.index("image name") if "image name" in low else None
        cols = [header.index(c) for c in FERPLUS_COLS]
        for row in reader:
            votes[row[i_u].strip()].append([int(row[c] or 0) for c in cols])
            named[row[i_u].strip()].append(True if i_n is None else bool(row[i_n].strip()))
    out = {}
    for name, key in USAGE:
        v, has_file = np.array(votes[key]), np.array(named[key])
        if len(v) != len(data[f"y_{name}"]):
            raise ValueError("FER+ labels do not line up with this FER2013 file. FER+ needs the "
                             "original fer2013.csv (or icml_face_data.csv), not the image folders.")
        top = v.argmax(1)
        unique_top = (v == v.max(1, keepdims=True)).sum(1) == 1
        keep = unique_top & (top < n_classes) & (v.sum(1) > 0) & has_file
        out[f"x_{name}"] = data[f"x_{name}"][keep]
        out[f"y_{name}"] = (top[keep] if n_classes == 8 else
                            np.array([FERPLUS_TO_OURS[t] for t in top[keep]])).astype(np.int64)
    return out


def _load_folder(split_dir: str):
    import cv2  # only needed for the image-folder version

    xs, ys, names = [], [], []
    for ci, cname in enumerate(CLASSES):
        cdir = os.path.join(split_dir, cname)
        if not os.path.isdir(cdir):
            raise FileNotFoundError(f"Missing class folder: {cdir}")
        for fn in sorted(os.listdir(cdir)):
            buf = np.fromfile(os.path.join(cdir, fn), dtype=np.uint8)  # safe for any path
            img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.shape != (IMG, IMG):
                img = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_AREA)
            xs.append(img)
            ys.append(ci)
            names.append(fn)
    return np.stack(xs), np.array(ys, dtype=np.int64), names


def _load_folders(root: str) -> dict:
    """Kaggle image-folder version (train/<class>/*.jpg, test/<class>/*.jpg).

    That version merges PublicTest and PrivateTest into one test folder. Its file names
    usually keep the origin (PublicTest_123.jpg / PrivateTest_456.jpg), which recovers the
    official split exactly. If they don't, the folder is split 50/50 per class with a
    fixed seed instead.
    """
    x_train, y_train, _ = _load_folder(os.path.join(root, "train"))
    x_te, y_te, names = _load_folder(os.path.join(root, "test"))
    pub = np.array([n.startswith("PublicTest") for n in names])
    priv = np.array([n.startswith("PrivateTest") for n in names])
    if pub.any() and priv.any() and (pub | priv).all():
        val_idx, test_idx = np.where(pub)[0], np.where(priv)[0]
        print(f"Official split recovered from file names: PublicTest {len(val_idx)}, "
              f"PrivateTest {len(test_idx)}")
    else:
        rng = np.random.default_rng(SPLIT_SEED)
        val_idx, test_idx = [], []
        for c in range(N_CLASSES):
            idx = rng.permutation(np.where(y_te == c)[0])
            val_idx.extend(idx[: len(idx) // 2])
            test_idx.extend(idx[len(idx) // 2:])
        val_idx, test_idx = np.sort(val_idx), np.sort(test_idx)
        print("No PublicTest/PrivateTest file names found: test folder split 50/50 per class")
    return dict(x_train=x_train, y_train=y_train, x_val=x_te[val_idx], y_val=y_te[val_idx],
                x_test=x_te[test_idx], y_test=y_te[test_idx])


def make_synthetic(n_train=4000, n_val=700, n_test=700, seed=0) -> dict:
    """Small fake dataset with the same shape as FER2013. Only for checking the install."""
    rng = np.random.default_rng(seed)
    prior = np.array([0.14, 0.02, 0.14, 0.25, 0.17, 0.11, 0.17])
    templates = rng.normal(0, 1, (N_CLASSES, 6, 6))

    def gen(n):
        y = rng.choice(N_CLASSES, size=n, p=prior)
        low = templates[y] + rng.normal(0, 1.0, (n, 6, 6))
        img = np.kron(low, np.ones((8, 8))) + rng.normal(0, 0.5, (n, IMG, IMG))
        img = np.clip(0.5 + 0.18 * img, 0, 1)  # fixed scaling, identical for every split
        return (img * 255).astype(np.uint8), y.astype(np.int64)

    x_tr, y_tr = gen(n_train)
    x_va, y_va = gen(n_val)
    x_te, y_te = gen(n_test)
    return dict(x_train=x_tr, y_train=y_tr, x_val=x_va, y_val=y_va, x_test=x_te, y_test=y_te,
                classes=np.array(CLASSES))


def load_fer2013(root: str = "data", synthetic: bool = False, labels: str = "fer") -> dict:
    """Returns uint8 arrays x_* [N,48,48] and int64 labels y_* for train / val / test.

    labels="fer"      original FER2013 labels, 7 classes
    labels="ferplus"  FER+ standard benchmark: majority of 10 annotators, 8 classes
    labels="ferplus7" FER+ majority labels, contempt dropped, 7 classes
    (FER+ needs fer2013new.csv from github.com/microsoft/FERPlus and the CSV version of FER2013)
    The returned dict also holds "classes", the class names in label order.
    """
    if synthetic:
        return make_synthetic()
    cache = os.path.join(root, f"{labels}_cache.npz")
    if os.path.exists(cache):
        data = dict(np.load(cache))
        data.setdefault("classes", np.array(LABEL_SETS[labels]))
        return data
    p = _find_csv(root)
    if p is not None:
        data = _load_csv(p)
    elif os.path.isdir(os.path.join(root, "train")) and os.path.isdir(os.path.join(root, "test")):
        data = _load_folders(root)
    else:
        raise FileNotFoundError(
            f"FER2013 not found in '{root}'. Put either fer2013.csv / icml_face_data.csv there, "
            f"or the Kaggle folders train/ and test/. See README.md.")
    if labels in ("ferplus", "ferplus7"):
        fp = os.path.join(root, "fer2013new.csv")
        if not os.path.exists(fp):
            raise FileNotFoundError(f"FER+ labels not found: put fer2013new.csv in '{root}'.")
        if p is None:
            raise ValueError("FER+ needs the CSV version of FER2013 (fer2013.csv or "
                             "icml_face_data.csv): its rows line up with fer2013new.csv; the image "
                             "folders do not.")
        data = _apply_ferplus(data, fp, 8 if labels == "ferplus" else 7)
    data["classes"] = np.array(LABEL_SETS[labels])
    np.savez_compressed(cache, **data)
    return data


# --------------------------------------------------------------------------- partition
def dirichlet_partition(y: np.ndarray, n_sites: int, alpha: float, seed: int,
                        min_size: int = 300) -> list[np.ndarray]:
    """Label-skew split (Hsu et al., 2019). Small alpha = more skew; alpha=100 is near-even."""
    rng = np.random.default_rng(seed)
    min_size = min(min_size, len(y) // (4 * n_sites))
    for _ in range(1000):
        parts = [[] for _ in range(n_sites)]
        for c in range(int(y.max()) + 1):
            idx = rng.permutation(np.where(y == c)[0])
            p = rng.dirichlet(alpha * np.ones(n_sites))
            cuts = (np.cumsum(p)[:-1] * len(idx)).astype(int)
            for k, chunk in enumerate(np.split(idx, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            return [np.sort(np.array(p, dtype=np.int64)) for p in parts]
    raise RuntimeError("Could not build a partition where every site has enough images.")


# --------------------------------------------------------------------------- site shift
SHIFT_NAMES = ["normal", "dim", "bright", "soft-focus", "low-contrast"]


def apply_shift(x: torch.Tensor, site: int) -> torch.Tensor:
    """Per-site capture condition (camera / lighting). x is float in [0,1], shape [N,1,48,48]."""
    kind = site % len(SHIFT_NAMES)
    if kind == 0:
        return x
    if kind == 1:
        return x * 0.6
    if kind == 2:
        return (x * 1.3 + 0.1).clamp(0, 1)
    if kind == 3:
        return F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
    return 0.5 + (x - 0.5) * 0.6


def _to_float(x_uint8: np.ndarray) -> torch.Tensor:
    """uint8 [N,H,W] (grey) or [N,H,W,3] (colour) -> float [N,C,H,W] in [0,1]."""
    x = torch.from_numpy(x_uint8).float().div_(255.0)
    return x.unsqueeze(1) if x.dim() == 3 else x.permute(0, 3, 1, 2).contiguous()


# --------------------------------------------------------------------------- federation
@dataclass
class Federation:
    site_x: list            # per site: images [n,1,48,48] or features [n,2,D] (view 1 = flipped)
    site_y: list            # per site: long tensor [n]
    val_x: torch.Tensor     # public set
    val_y: torch.Tensor
    test_x: torch.Tensor    # private test (global metric)
    test_y: torch.Tensor
    test_raw: torch.Tensor  # private test before any shift (for per-site evaluation)
    class_weights: torch.Tensor
    site_label_mix: np.ndarray  # [n_sites, n_classes], rows sum to 1
    meta: dict = field(default_factory=dict)
    classes: list = field(default_factory=lambda: list(CLASSES))

    @property
    def n_classes(self):
        return len(self.classes)

    @property
    def n_sites(self):
        return len(self.site_x)

    @property
    def sizes(self):
        return [len(y) for y in self.site_y]

    def pooled(self):
        """What a central server would hold if every site uploaded its data."""
        return torch.cat(self.site_x), torch.cat(self.site_y)


def _mixed(x: torch.Tensor, probs: np.ndarray, seed: int) -> torch.Tensor:
    """Give every image the capture condition of a random site (proportional to site size)."""
    rng = np.random.default_rng(seed)
    assign = rng.choice(len(probs), size=len(x), p=probs)
    out = x.clone()
    for k in range(len(probs)):
        m = torch.from_numpy(assign == k)
        if m.any():
            out[m] = apply_shift(x[m], k)
    return out


def build_federation(data: dict, n_sites: int = 5, alpha: float = 0.5, seed: int = 0,
                     shift: bool = False, device: str = "cpu") -> Federation:
    """data holds either uint8 images (x_*: [N,48,48]) or float features (x_*: [N,D] plus
    x_train_flip: features of the mirrored training images, used as augmentation)."""
    features = data["x_train"].dtype != np.uint8
    classes = [str(c) for c in data.get("classes", CLASSES)]
    n_cls = len(classes)
    if features and shift:
        raise ValueError("--shift only applies to raw images (the CNN).")
    parts = dirichlet_partition(data["y_train"], n_sites, alpha, seed)
    sizes = np.array([len(p) for p in parts], dtype=np.float64)
    probs = sizes / sizes.sum()
    y_train = torch.from_numpy(data["y_train"])
    meta = dict(n_sites=n_sites, alpha=alpha, seed=seed, shift=shift,
                sizes=[int(s) for s in sizes], n_train=int(sizes.sum()),
                raw_face_mb=float(data["x_train"][0].size * len(data["y_train"]) / 1e6)
                if data["x_train"].dtype == np.uint8 else
                float(data.get("raw_face_bytes", len(data["y_train"]) * IMG * IMG)) / 1e6)

    if features:
        # standardise with statistics of the PUBLIC set only, so no site reveals anything
        mean = data["x_val"].astype(np.float32).mean(0)
        std = data["x_val"].astype(np.float32).std(0) + 1e-6
        norm = lambda a: torch.from_numpy((a.astype(np.float32) - mean) / std)  # noqa: E731
        x_train = torch.stack([norm(data["x_train"]), norm(data["x_train_flip"])], dim=1)
        val_raw, test_raw = norm(data["x_val"]), norm(data["x_test"])
        val_x, test_x = val_raw, test_raw
        meta.update(in_dim=int(mean.shape[0]), feat_mean=mean.tolist(), feat_std=std.tolist())
    else:
        x_train = _to_float(data["x_train"])
        val_raw, test_raw = _to_float(data["x_val"]), _to_float(data["x_test"])
        val_x = _mixed(val_raw, probs, seed + 101) if shift else val_raw
        test_x = _mixed(test_raw, probs, seed + 202) if shift else test_raw

    site_x, site_y = [], []
    for k, idx in enumerate(parts):
        xk = x_train[idx]
        site_x.append((apply_shift(xk, k) if shift else xk).to(device))
        site_y.append(y_train[idx].to(device))

    # class weights come from the PUBLIC set, so no site reveals its label counts
    counts = np.bincount(data["y_val"], minlength=n_cls).astype(np.float64) + 1.0
    w = (counts.sum() / counts) ** 0.5
    w = w / w.mean()

    mix = np.stack([np.bincount(data["y_train"][idx], minlength=n_cls) / len(idx)
                    for idx in parts])
    return Federation(
        site_x=site_x, site_y=site_y,
        val_x=val_x.to(device), val_y=torch.from_numpy(data["y_val"]).to(device),
        test_x=test_x.to(device), test_y=torch.from_numpy(data["y_test"]).to(device),
        test_raw=test_raw.to(device),
        class_weights=torch.tensor(w, dtype=torch.float32, device=device),
        site_label_mix=mix, meta=meta, classes=classes,
    )
