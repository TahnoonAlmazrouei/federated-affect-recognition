"""Cross-dataset test: how does a model trained on FER+ do on faces from another dataset?

    python -m fedfer.crossdata --model results_v3/models/<run>.pt --dataset expw --root data/ExpW
    python -m fedfer.crossdata --model results_v3/models/<run>.pt --dataset rafdb --root data/RAF-DB
    python -m fedfer.crossdata --model results_v3/models/<run>.pt --dataset kdef --root data/KDEF

Every face is cropped, turned grey and resized to 48x48, the format the models were trained
on. Scores use only the classes both label sets share (contempt is not in ExpW, RAF-DB or
KDEF); a prediction of a class the dataset lacks counts as wrong. If the dataset has
demographic labels (RAF-DB: gender, race, age group), accuracy is also reported per group.
Results go to <out>/crossdata/<run>__<dataset>.json; a cache of the cropped faces goes to
<root>/fedfer_<dataset>_cache.npz so the next model loads in seconds.

Expected folder layouts (as distributed by the dataset authors):
  ExpW   <root>/label/label.lst and <root>/image/origin/*.jpg
  RAF-DB <root>/basic/EmoLabel/list_patition_label.txt, <root>/basic/Image/aligned/*_aligned.jpg
         and (optional, for demographics) <root>/basic/Annotation/manual/*_manu_attri.txt
  KDEF   <root>/<session>/<file>.JPG, e.g. KDEF/AF01/AF01AFS.JPG (straight-on photos only)
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch

# names used by each dataset -> our class names
EXPW_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
RAF_LABELS = {1: "surprise", 2: "fear", 3: "disgust", 4: "happy", 5: "sad", 6: "angry",
              7: "neutral"}
KDEF_CODES = {"AF": "fear", "AN": "angry", "DI": "disgust", "HA": "happy", "NE": "neutral",
              "SA": "sad", "SU": "surprise"}
RAF_GENDER = {0: "male", 1: "female", 2: "unsure"}
RAF_RACE = {0: "Caucasian", 1: "African-American", 2: "Asian"}
RAF_AGE = {0: "0-3", 1: "4-19", 2: "20-39", 3: "40-69", 4: "70+"}


def _imread(path, color=False):
    import cv2
    img = cv2.imread(path, cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise OSError(f"cannot read {path}")
    return img


def _square(img, top, left, bottom, right, margin=0.1):
    """Square crop around a box, with a margin, clipped to the image."""
    h, w = img.shape[:2]
    cy, cx = (top + bottom) / 2, (left + right) / 2
    side = max(bottom - top, right - left) * (1 + 2 * margin)
    y0, x0 = int(max(0, cy - side / 2)), int(max(0, cx - side / 2))
    y1, x1 = int(min(h, cy + side / 2)), int(min(w, cx + side / 2))
    return img[y0:y1, x0:x1]


def _to48(face):
    import cv2
    if face.ndim == 3:
        face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    return cv2.resize(face, (48, 48), interpolation=cv2.INTER_AREA)


# Each iterator yields (face crop, our class name, demographic labels) in a fixed order, so the
# 48x48 cache and the FairFace annotations (fedfer.annotate_fairface) line up row by row.
def iter_expw(root, limit=None, color=False):
    rows = []
    with open(os.path.join(root, "label", "label.lst")) as f:
        for line in f:
            p = line.split()
            if len(p) >= 8:
                rows.append(p)
    rows = rows[:limit] if limit else rows
    last, img = None, None
    for name, _fid, top, left, right, bottom, _conf, lab in rows:
        path = os.path.join(root, "image", "origin", name)
        if not os.path.exists(path):
            continue
        if name != last:   # the faces of one photo are listed together
            img, last = _imread(path, color), name
        face = _square(img, int(top), int(left), int(bottom), int(right))
        if face.size == 0:
            continue
        yield face, EXPW_LABELS[int(lab)], {}


def iter_rafdb(root, limit=None, color=False, split="test"):
    base = os.path.join(root, "basic") if os.path.isdir(os.path.join(root, "basic")) else root
    lab_file = glob.glob(os.path.join(base, "EmoLabel", "list_pat*ition_label.txt"))[0]
    with open(lab_file) as f:
        items = [line.split() for line in f if line.strip()]
    items = [it for it in items if split == "all" or it[0].startswith(split)]
    for name, lab in items[:limit] if limit else items:
        stem = os.path.splitext(name)[0]
        path = os.path.join(base, "Image", "aligned", stem + "_aligned.jpg")
        if not os.path.exists(path):
            path = os.path.join(base, "Image", "original", name)
        if not os.path.exists(path):
            continue
        groups = {}
        attr = os.path.join(base, "Annotation", "manual", stem + "_manu_attri.txt")
        if os.path.exists(attr):
            with open(attr) as f:
                vals = [line.strip() for line in f if line.strip()]
            if len(vals) >= 3:   # 5 landmark lines, then gender, race, age
                groups = dict(gender=RAF_GENDER.get(int(vals[-3])),
                              race=RAF_RACE.get(int(vals[-2])), age=RAF_AGE.get(int(vals[-1])))
        yield _imread(path, color), RAF_LABELS[int(lab)], groups


def _face_box(img):
    """Largest face from OpenCV's Haar detector, or None if the detector is unavailable."""
    import cv2
    path = os.path.join(cv2.data.haarcascades if hasattr(cv2, "data") else "",
                        "haarcascade_frontalface_default.xml")
    if not os.path.exists(path):
        return None
    grey = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = cv2.CascadeClassifier(path).detectMultiScale(grey, 1.1, 5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    return y, x, y + h, x + w


def iter_kdef(root, limit=None, color=False):
    paths = sorted(glob.glob(os.path.join(root, "**", "*.[jJ][pP]*[gG]"), recursive=True))
    n = 0
    for path in paths:
        stem = os.path.splitext(os.path.basename(path))[0].upper()   # e.g. AF01AFS
        if len(stem) != 7 or stem[-1] != "S" or stem[4:6] not in KDEF_CODES:
            continue   # straight-on photos only
        if limit and n >= limit:
            return
        img = _imread(path, color)
        box = _face_box(img)
        if box is None:   # KDEF photos are centred: fall back to a fixed crop of the face
            h, w = img.shape[:2]
            box = (int(h * 0.22), int(w * 0.12), int(h * 0.78), int(w * 0.88))
        n += 1
        yield (_square(img, *box, margin=0.05), KDEF_CODES[stem[4:6]],
               dict(gender={"F": "female", "M": "male"}.get(stem[1], "unknown")))


ITERATORS = {"expw": iter_expw, "rafdb": iter_rafdb, "kdef": iter_kdef}


def _load(name, root, limit=None):
    xs, ys, groups = [], [], {}
    for i, (face, label, g) in enumerate(ITERATORS[name](root, limit)):
        xs.append(_to48(face))
        ys.append(label)
        for k, v in g.items():
            groups.setdefault(k, [None] * i).append(v)
        for k in groups:
            if len(groups[k]) < i + 1:
                groups[k].append(None)
    groups = {k: np.array([v or "unknown" for v in vals]) for k, vals in groups.items()}
    return dict(x=np.stack(xs), y=np.array(ys), groups=groups)


def load_cached(name, root, limit=None):
    """48x48 faces + labels (+ any demographic labels), cached. Apparent demographics from
    FairFace (fedfer.annotate_fairface) are added as apparent_gender / _race / _age."""
    cache = os.path.join(root, f"fedfer_{name}_cache.npz")
    if os.path.exists(cache) and not limit:
        z = np.load(cache, allow_pickle=True)
        d = dict(x=z["x"], y=z["y"], groups=z["groups"].item())
    else:
        d = _load(name, root, limit=limit)
        if not limit:
            np.savez_compressed(cache, x=d["x"], y=d["y"],
                                groups=np.array(d["groups"], dtype=object))
    ff = os.path.join(root, f"fedfer_{name}_fairface.csv")
    if os.path.exists(ff) and not limit:
        import csv
        with open(ff) as f:
            rows = list(csv.DictReader(f))
        if len(rows) != len(d["y"]):
            print(f"WARNING: {ff} has {len(rows)} rows but the dataset has {len(d['y'])}; "
                  f"ignoring it (re-run fedfer.annotate_fairface)")
        else:
            for k in ("gender", "race", "age"):
                d["groups"]["apparent_" + k] = np.array([r[k] for r in rows])
    return d


def macro_f1_acc(pred, y, k):
    f1s = []
    for c in range(k):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        if tp + fn == 0:
            continue    # class absent from this dataset
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1s)), float((pred == y).mean())


def evaluate(model_path, data, batch=128, device=None, n_boot=1000):
    from .export_onnx import Deployable
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = Deployable(model_path).eval().to(device)
    classes = model.ckpt["classes"]
    keep = np.isin(data["y"], classes)
    y = np.array([classes.index(c) for c in data["y"][keep]])
    x = data["x"][keep]
    logits = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch]).float().div(255).unsqueeze(1).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits.append(model(xb).float().cpu())
    logits = torch.cat(logits) / model.ckpt.get("temperature", 1.0)
    pred = logits.argmax(1).numpy()
    shared = sorted(set(y.tolist()))
    f1, acc = macro_f1_acc(pred, y, len(classes))
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        boots.append(macro_f1_acc(pred[idx], y[idx], len(classes))[0])
    recall = {classes[c]: float((pred[y == c] == c).mean()) for c in shared}
    out = dict(n=int(len(y)), classes_scored=[classes[c] for c in shared], macro_f1=f1, acc=acc,
               macro_f1_ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
               recall=recall, groups={})
    for gname, gvals in data["groups"].items():
        gv = gvals[keep]
        res = {}
        for g in sorted(set(gv.tolist())):
            m = gv == g
            if m.sum() >= 20 and g not in ("unknown", "unsure"):
                gf1, gacc = macro_f1_acc(pred[m], y[m], len(classes))
                res[g] = dict(n=int(m.sum()), acc=gacc, macro_f1=gf1)
        if res:
            accs = [v["acc"] for v in res.values()]
            out["groups"][gname] = dict(per_group=res, worst=min(accs), gap=max(accs) - min(accs))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", nargs="+", required=True, help="one or more .pt files")
    p.add_argument("--dataset", required=True, choices=sorted(ITERATORS))
    p.add_argument("--root", required=True, help="the dataset folder")
    p.add_argument("--out", default="results_v3")
    p.add_argument("--limit", type=int, default=None, help="first N faces only (quick check)")
    args = p.parse_args()

    t0 = time.time()
    data = load_cached(args.dataset, args.root, args.limit)
    print(f"{args.dataset}: {len(data['y'])} faces loaded in {time.time() - t0:.0f}s; "
          f"demographic labels: {', '.join(data['groups']) or 'none'}")
    os.makedirs(os.path.join(args.out, "crossdata"), exist_ok=True)
    for path in args.model:
        res = evaluate(path, data)
        name = os.path.splitext(os.path.basename(path))[0]
        res.update(model=name, dataset=args.dataset)
        with open(os.path.join(args.out, "crossdata", f"{name}__{args.dataset}.json"), "w") as f:
            json.dump(res, f, indent=1)
        ci = res["macro_f1_ci95"]
        line = (f"[{name} on {args.dataset}] macro-F1 {res['macro_f1']:.3f} "
                f"[{ci[0]:.3f}-{ci[1]:.3f}] | acc {res['acc']:.3f} | n {res['n']}")
        for g, v in res["groups"].items():
            line += f" | {g}: worst {v['worst']:.3f}, gap {v['gap']:.3f}"
        print(line)


if __name__ == "__main__":
    main()
