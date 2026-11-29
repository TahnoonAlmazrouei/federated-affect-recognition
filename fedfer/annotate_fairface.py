"""Estimate apparent gender, race and age for every face of a test dataset with FairFace.

    python -m fedfer.annotate_fairface --dataset expw --root data/ExpW \
        --weights data/fairface/res34_fair_align_multi_7_20190809.pt

ExpW and KDEF have no demographic labels (KDEF has gender only). The published workaround
(Dominguez-Catena et al. 2022-2024) is to estimate *apparent* attributes with the public
FairFace model (Karkkainen & Joo, WACV 2021). The weights file comes from the FairFace GitHub
page (github.com/dchen236/FairFace, "race_7" model). The output is
<root>/fedfer_<dataset>_fairface.csv, one row per face in the same order as the
fedfer.crossdata cache; fedfer.crossdata then reports accuracy per apparent group.

These are a classifier's estimates of how a face looks, not the person's identity: the
report must say so. FairFace's race_7 groups and binary gender are its own label scheme.
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn as nn

from .crossdata import ITERATORS

RACE = ["White", "Black", "Latino_Hispanic", "East Asian", "Southeast Asian", "Indian",
        "Middle Eastern"]
GENDER = ["male", "female"]
AGE = ["0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"]
# coarser groups for the report, so every group has enough faces
AGE_GROUP = {"0-2": "0-19", "3-9": "0-19", "10-19": "0-19", "20-29": "20-39",
             "30-39": "20-39", "40-49": "40-59", "50-59": "40-59", "60-69": "60+", "70+": "60+"}


def fairface_model(weights, device):
    import torchvision
    m = torchvision.models.resnet34(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 18)   # 7 race + 2 gender + 9 age
    if os.environ.get("FEDFER_RANDOM_INIT") != "1":
        m.load_state_dict(torch.load(weights, map_location="cpu"))
    return m.eval().to(device)


def _batch(faces, device):
    import cv2
    x = np.stack([cv2.cvtColor(cv2.resize(f, (224, 224), interpolation=cv2.INTER_LINEAR),
                               cv2.COLOR_BGR2RGB) for f in faces]).astype(np.float32) / 255
    x = torch.from_numpy(x).permute(0, 3, 1, 2).to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=sorted(ITERATORS))
    p.add_argument("--root", required=True)
    p.add_argument("--weights", required=True, help="res34_fair_align_multi_7_20190809.pt")
    p.add_argument("--batch", type=int, default=128)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = fairface_model(args.weights, device)
    rows, faces = [], []

    def flush():
        with torch.no_grad():
            out = model(_batch(faces, device)).float().cpu()
        r, g, a = (out[:, :7].softmax(1), out[:, 7:9].softmax(1), out[:, 9:18].softmax(1))
        for i in range(len(faces)):
            age = AGE[int(a[i].argmax())]
            rows.append(dict(race=RACE[int(r[i].argmax())], gender=GENDER[int(g[i].argmax())],
                             age=AGE_GROUP[age], age_fine=age,
                             race_conf=f"{float(r[i].max()):.3f}",
                             gender_conf=f"{float(g[i].max()):.3f}"))
        faces.clear()

    for face, _label, _groups in ITERATORS[args.dataset](args.root, color=True):
        faces.append(face)
        if len(faces) == args.batch:
            flush()
            if len(rows) % (args.batch * 20) == 0:
                print(f"  {len(rows)} faces")
    if faces:
        flush()
    path = os.path.join(args.root, f"fedfer_{args.dataset}_fairface.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path}: {len(rows)} faces")
    for k in ("gender", "race", "age"):
        vals, counts = np.unique([r[k] for r in rows], return_counts=True)
        print(f"  {k}: " + ", ".join(f"{v} {c}" for v, c in zip(vals, counts)))


if __name__ == "__main__":
    main()
