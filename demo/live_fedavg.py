"""Live demo of the federated training itself: watch the shared model improve round by
round while only weights travel. Use this in the presentation before the webcam demo.

    python demo/live_fedavg.py --rounds 8 --local-epochs 5
"""
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fedfer.engine import base_parser, make_federation, resolve  # noqa: E402
from fedfer.fedavg import run_fedavg  # noqa: E402

BLUE, ORANGE, INK2, GRID = "#2a78d6", "#eb6834", "#52514e", "#e1e0d9"


def main():
    p = base_parser(__doc__)
    p.add_argument("--local-epochs", type=int, default=None)
    args = p.parse_args()
    resolve(args)
    if args.local_epochs is None:
        from fedfer.model import DEFAULTS
        args.local_epochs = DEFAULTS.get(args.backbone, DEFAULTS["cnn"])["local_epochs"]
    if "--rounds" not in sys.argv:
        args.rounds = 8
    fed = make_federation(args)
    raw_mb = fed.meta["raw_face_mb"] if "raw_face_mb" in fed.meta else fed.meta["n_train"] * 48 * 48 / 1e6

    plt.ion()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.suptitle(f"FedAvg across {fed.n_sites} sites — face images sent to the server: 0",
                 fontweight="bold")
    rounds, f1s, mbs = [], [], []

    def on_round(row, _model):
        rounds.append(row["round"])
        f1s.append(row["val_macro_f1"] * 100)
        mbs.append(row["comm_mb"])
        for ax in (ax1, ax2):
            ax.clear()
            ax.grid(color=GRID)
            ax.spines[["top", "right"]].set_visible(False)
        ax1.plot(rounds, f1s, color=BLUE, marker="o", linewidth=2)
        ax1.set_xlim(0.5, args.rounds + 0.5)
        ax1.set_xlabel("Round")
        ax1.set_ylabel("Validation macro-F1 (%)")
        ax1.set_title(f"Shared model after round {row['round']}: {f1s[-1]:.1f}%", loc="left")
        ax2.plot(rounds, mbs, color=ORANGE, marker="o", linewidth=2)
        ax2.axhline(raw_mb, color=INK2, linestyle="--", linewidth=1.5)
        ax2.text(0.6, raw_mb, f" uploading the raw faces instead: {raw_mb:.0f} MB", va="bottom",
                 color=INK2, fontsize=9)
        ax2.set_xlim(0.5, args.rounds + 0.5)
        ax2.set_ylim(0, max(raw_mb * 1.3, mbs[-1] * 1.15))
        ax2.set_xlabel("Round")
        ax2.set_ylabel("Model weights sent so far (MB)")
        ax2.set_title("Communication (weights only)", loc="left")
        fig.tight_layout()
        plt.pause(0.05)

    run_fedavg(fed, args.rounds, args.local_epochs, args.lr, args.batch, args.seed,
               opt=args.opt, on_round=on_round)
    plt.ioff()
    print("Done. Close the window to exit.")
    plt.show()


if __name__ == "__main__":
    main()
