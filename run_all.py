"""Runs every Phase 1 experiment, in order, then builds the tables and figures.

    python run_all.py                       # FER+ (8 classes), 3 models, 3 seeds
    python run_all.py --quick               # seed 0 only
    python run_all.py --models resnet18     # one model only
    python run_all.py --labels fer          # original FER2013 labels (e.g. image-folder data)
    python run_all.py --synthetic --smoke   # install check on fake data

Models (each with its own learning rate, batch, input size, rounds R and local epochs E;
see DEFAULTS in fedfer/model.py):
  clip_b16       linear head on frozen CLIP ViT-B/16 features   (head chosen vs DINOv2 first)
  resnet18       ImageNet-pretrained ResNet-18, fully fine-tuned
  clip_b16_lora  CLIP ViT-B/16 with LoRA adapters + head

For each model and seed:
  centralized and local-only, trained for R x E epochs (the same compute as federated)
  FedAvg at alpha = 100 / 0.5 / 0.1
  FedProx at alpha = 0.5 / 0.1, with mu tuned once on PublicTest (seed 0, alpha 0.1)
  FedAvg with uniform aggregation at alpha = 0.5 / 0.1
  FedAvg with fp16 uploads at alpha = 0.5
Every run also reports per-site personalization (head fine-tuned at each site).

Safe to stop and restart: finished runs are skipped. Seed 0 of everything runs first.
"""
import argparse
import json
import os
import subprocess
import sys
import time

from fedfer.model import DEFAULTS

ALPHAS = [100, 0.5, 0.1]
MU_GRID = [0.001, 0.01, 0.1]
HEAD_CANDIDATES = ["dinov2_s", "clip_b16"]
MAIN_ALPHA = 0.5


def run(job, common, check=True):
    print(f"\n=== python -m {' '.join(job)} ===", flush=True)
    return subprocess.run([sys.executable, "-m"] + job + common, check=check).returncode == 0


def best_val(out, name):
    path = os.path.join(out, "runs", name + ".json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return max(h["val_macro_f1"] for h in json.load(f)["history"])


def prefix(model, labels):
    return ("" if model == "cnn" else f"{model}_") + ("" if labels == "fer" else f"{labels}_")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results_v3")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--models", nargs="+", default=["clip_b16", "resnet18", "clip_b16_lora"],
                   help="any of: clip_b16 (head), resnet18, clip_b16_lora, cnn")
    p.add_argument("--labels", default="ferplus", choices=["fer", "ferplus", "ferplus7"])
    p.add_argument("--quick", action="store_true", help="seed 0 only")
    p.add_argument("--synthetic", action="store_true", help="fake data (install check)")
    p.add_argument("--smoke", action="store_true", help="tiny settings (install check)")
    args = p.parse_args()

    seeds = [0] if (args.quick or args.smoke) else args.seeds
    alphas = [0.5] if args.smoke else ALPHAS
    mu_grid = [0.01] if args.smoke else MU_GRID
    common = ["--data", args.data, "--out", args.out, "--labels", args.labels] + \
        (["--synthetic"] if args.synthetic else []) + (["--personalize", "2", "--size", "112"] if args.smoke else [])
    t0 = time.time()
    models = list(args.models)

    def rounds_epochs(m):
        d = DEFAULTS[m]
        return (1, 1) if args.smoke else (d["rounds"], d["local_epochs"])

    # ---- 1. which frozen backbone for the head model (on PublicTest, never the test set)
    if "clip_b16" in models:
        cands = ["random"] if args.synthetic else HEAD_CANDIDATES
        scores = {}
        for b in cands:
            R, E = rounds_epochs(b)
            run(["fedfer.central", "--backbone", b, "--seed", "0", "--alpha", str(MAIN_ALPHA),
                 "--rounds", str(R * E)], common, check=False)
            s = best_val(args.out, f"{prefix(b, args.labels)}central_s0")
            if s is not None:
                scores[b] = s
        if scores:
            chosen = max(scores, key=scores.get)
            models[models.index("clip_b16")] = chosen
            os.makedirs(args.out, exist_ok=True)
            with open(os.path.join(args.out, "backbone_choice.json"), "w") as f:
                json.dump(dict(chosen=chosen, val_macro_f1=scores,
                               rule="best PublicTest macro-F1 of a centralized linear head, "
                                    "seed 0"), f, indent=1)
            print(f"\n>>> Head backbone chosen on PublicTest: {chosen} {scores}")
        else:
            print("!! No frozen backbone could be loaded; skipping the head model.")
            models.remove("clip_b16")

    mu_choice = {}

    def tune_mu(m):
        """FedProx mu, picked once per model on PublicTest (seed 0, strong skew)."""
        R, E = rounds_epochs(m)
        scores = {}
        for mu in mu_grid:
            run(["fedfer.fedavg", "--backbone", m, "--seed", "0", "--alpha", "0.1",
                 "--rounds", str(R), "--local-epochs", str(E), "--mu", str(mu)], common)
            scores[mu] = best_val(args.out,
                                  f"{prefix(m, args.labels)}fedprox_mu{mu:g}_a0.1_E{E}_s0")
        best = max(scores, key=scores.get)
        mu_choice[m] = dict(chosen=best, val_macro_f1=scores)
        with open(os.path.join(args.out, f"mu_choice_{m}.json"), "w") as f:
            json.dump(mu_choice[m], f, indent=1)
        print(f"\n>>> FedProx mu for {m}: {best} {scores}")
        return best

    def jobs_for(m, s):
        R, E = rounds_epochs(m)
        base = ["--backbone", m, "--seed", str(s)]
        fed = lambda a, *x: ["fedfer.fedavg", "--alpha", str(a), "--rounds", str(R),  # noqa
                             "--local-epochs", str(E), *x] + base
        jobs = [["fedfer.central", "--alpha", str(MAIN_ALPHA), "--rounds", str(R * E)] + base,
                ["fedfer.local_only", "--alpha", str(MAIN_ALPHA), "--rounds", str(R * E)] + base]
        jobs += [fed(a) for a in alphas]
        mu = mu_choice.get(m) and mu_choice[m]["chosen"]
        if mu is None:
            mu = tune_mu(m)
        jobs += [fed(a, "--mu", str(mu)) for a in ([0.5, 0.1] if not args.smoke else [0.1])]
        jobs += [fed(a, "--agg", "uniform") for a in ([0.5, 0.1] if not args.smoke else [0.1])]
        jobs.append(fed(MAIN_ALPHA, "--fp16"))
        return jobs

    os.makedirs(args.out, exist_ok=True)
    for s in seeds:
        for m in models:
            for i, job in enumerate(jobs_for(m, s), 1):
                print(f"\n[seed {s} | {m} | {i}]  elapsed {(time.time() - t0) / 60:.0f} min",
                      end="")
                run(job, common)
    subprocess.run([sys.executable, "-m", "fedfer.report", "--out", args.out], check=True)
    print(f"\nAll done in {(time.time() - t0) / 60:.0f} min. Open {args.out}/summary.md")


if __name__ == "__main__":
    main()
