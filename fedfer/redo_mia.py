"""Recompute the membership-inference numbers of finished runs with the non-saturating score.

    python -m fedfer.redo_mia --out results_v3

Runs finished before this fix scored the attack on the float32 loss, which is exactly 0 for
every very confident face, so members and non-members tied and the true-positive rates at 1% and
0.1% false positives came out as 0. The AUC was already tie-aware and changes little. This script
reloads each saved model, rebuilds the same data split and the same attacked subset, and rewrites
final.mia in the run's JSON. Runs already scored with the new method are skipped. Local-only runs
save no model, so they are listed at the end to be re-run (delete their JSON and run run_all.py).
"""
import argparse
import glob
import json
import os
from types import SimpleNamespace

import torch

from .engine import get_device, load_trained, make_federation, mia_eval, mia_members, predict


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results_v3")
    p.add_argument("--data", default="data")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--force", action="store_true", help="redo runs already rescored")
    args = p.parse_args()

    redo_local, done = [], 0
    for path in sorted(glob.glob(os.path.join(args.out, "runs", "*.json"))):
        with open(path) as f:
            r = json.load(f)
        name = os.path.splitext(os.path.basename(path))[0]
        if r["final"]["mia"].get("score") and not args.force:
            continue
        if r["method"] == "local":
            redo_local.append(path)
            continue
        ckpt = os.path.join(args.out, "models", name + ".pt")
        if not os.path.exists(ckpt):
            print(f"[{name}] no saved model, skipped")
            continue
        fa = SimpleNamespace(backbone=r["model"], data=args.data, synthetic=args.synthetic,
                             labels=r.get("labels", "fer"), sites=r["data"]["n_sites"],
                             alpha=r["alpha"], seed=r["seed"], shift=r["data"].get("shift", False),
                             size=r.get("size"))
        fed = make_federation(fa)
        model, _ = load_trained(ckpt)
        model = model.to(get_device()).eval()
        px, py = fed.pooled()
        mx, my = mia_members(px, py, len(fed.test_y), r["seed"])
        new = mia_eval(predict(model, mx), my, predict(model, fed.test_x), fed.test_y.cpu())
        old = r["final"]["mia"]
        r["final"]["mia"] = new
        with open(path, "w") as f:
            json.dump(r, f, indent=1)
        done += 1
        print(f"[{name}] AUC {old['auc']:.3f} -> {new['auc']:.3f} | TPR@1%FPR "
              f"{old.get('tpr_at_1pct_fpr', 0):.4f} -> {new['tpr_at_1pct_fpr']:.4f} | "
              f"TPR@0.1%FPR {old.get('tpr_at_01pct_fpr', 0):.4f} -> {new['tpr_at_01pct_fpr']:.4f}",
              flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"Rescored {done} run(s).")
    if redo_local:
        print("Local-only runs keep no model and must be re-run (about 10 min for ResNet-18, "
              "30 min for LoRA, 1 min for the head):")
        for path in redo_local:
            print(f"  rm {path}")
        print("then: python run_all.py --quick   (everything else is skipped)")


if __name__ == "__main__":
    main()
