"""The DP-SGD experiment: privacy budget epsilon vs accuracy and leakage, CLIP linear head.

    python -m fedfer.run_dp --out results_v3

1. Picks the DP learning rate on PublicTest (seed 0, epsilon 3) from {0.1, 0.5, 2}.
2. Runs epsilon in {inf (clipping only), 8, 3, 1} for seeds 0, 1, 2 at moderate skew (alpha 0.5).
3. Rebuilds the report. Each run takes about a minute on the GPU.
"""
import argparse
import glob
import json
import os
import subprocess
import sys


def run(args, extra):
    cmd = [sys.executable, "-m", "fedfer.dp_fedavg", "--backbone", args.backbone,
           "--labels", args.labels, "--alpha", str(args.alpha), "--data", args.data,
           "--out", args.out] + (["--synthetic"] if args.synthetic else []) + extra
    print("===", " ".join(cmd[2:]), "===", flush=True)
    subprocess.run(cmd, check=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="results_v3")
    p.add_argument("--data", default="data")
    p.add_argument("--backbone", default="clip_b16")
    p.add_argument("--labels", default="ferplus")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epsilons", nargs="+", default=["inf", "8", "3", "1"])
    p.add_argument("--lrs", nargs="+", default=["0.1", "0.5", "2"])
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--rounds", default=None)
    args = p.parse_args()
    extra_r = ["--rounds", args.rounds] if args.rounds else []

    scores = {}
    for lr in args.lrs:
        run(args, ["--seed", "0", "--epsilon", "3", "--dp-lr", lr] + extra_r)
        hits = glob.glob(os.path.join(args.out, "runs", f"*dpfedavg_eps3_a{float(args.alpha):g}"
                                                         f"_E*_lr{float(lr):g}_s0.json"))
        if hits:
            with open(hits[0]) as f:
                scores[lr] = max(h["val_macro_f1"] for h in json.load(f)["history"])
    best = max(scores, key=scores.get)
    choice = dict(val_macro_f1=scores, chosen=float(best),
                  rule="best PublicTest macro-F1 at epsilon 3, seed 0")
    with open(os.path.join(args.out, "dp_lr_choice.json"), "w") as f:
        json.dump(choice, f, indent=1)
    print(f">>> DP learning rate chosen on PublicTest: {best} {scores}", flush=True)

    for s in args.seeds:
        for e in args.epsilons:
            run(args, ["--seed", str(s), "--epsilon", e, "--dp-lr", best] + extra_r)
    subprocess.run([sys.executable, "-m", "fedfer.report", "--out", args.out], check=False)


if __name__ == "__main__":
    main()
