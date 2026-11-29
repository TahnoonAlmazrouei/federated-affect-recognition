"""Lower bound: every site trains alone on its own faces and shares nothing.

    python -m fedfer.local_only --backbone resnet18 --labels ferplus --alpha 0.5 --rounds 60

--rounds is the number of epochs each site trains (run_all.py matches it to the federated
runs' rounds x local epochs, so the total compute is the same).
"""
import time

import numpy as np

from .engine import (base_parser, cosine_lr, final_eval, fmt_alpha, make_federation, new_model,
                     record_base, resolve, run_exists, run_prefix, save_run, set_seed,
                     train_epochs)


def main():
    args = resolve(base_parser(__doc__).parse_args())
    name = f"{run_prefix(args)}local_a{fmt_alpha(args.alpha)}_s{args.seed}"
    if run_exists(args.out, name):
        return print(f"[{name}] already done, skipping")
    fed = make_federation(args)
    t0 = time.time()
    per_site = []
    for k in range(fed.n_sites):
        set_seed(args.seed * 100 + k)
        model = new_model(fed)
        for ep in range(args.rounds):
            train_epochs(model, fed.site_x[k], fed.site_y[k], 1,
                         cosine_lr(ep, args.rounds, args.lr), fed.class_weights, args.batch,
                         args.opt)
        f = final_eval(model, fed, fed.site_x[k], fed.site_y[k], args.seed)
        f["own_site_acc"] = f["sites"]["acc"][k]
        per_site.append(f)
        print(f"  site {k}: test macro-F1 {f['test']['macro_f1']:.3f} | own-site acc "
              f"{f['own_site_acc']:.3f} | MIA AUC {f['mia']['auc']:.3f}", flush=True)
        del model
    secs = time.time() - t0

    def mean(path):
        vals = []
        for f in per_site:
            v = f
            for key in path:
                v = v[key]
            vals.append(v)
        return float(np.mean(vals))

    own = [f["own_site_acc"] for f in per_site]
    # same shape as the other runs, averaged over the separate site models
    final = dict(
        test=dict(acc=mean(["test", "acc"]), macro_f1=mean(["test", "macro_f1"]),
                  recall=np.mean([f["test"]["recall"] for f in per_site], axis=0).tolist()),
        confidence=dict(ece_raw=mean(["confidence", "ece_raw"]),
                        ece_calibrated=mean(["confidence", "ece_calibrated"]),
                        coverage=mean(["confidence", "coverage"]),
                        selective_acc=float(np.mean([f["confidence"]["selective_acc"]
                                                     for f in per_site
                                                     if f["confidence"]["selective_acc"]
                                                     is not None] or [np.nan]))),
        sites=dict(acc=own, worst=float(min(own)), best=float(max(own)),
                   gap=float(max(own) - min(own)), std=float(np.std(own)),
                   mean=float(np.mean(own))),
        mia=dict(auc=mean(["mia", "auc"]), tpr_at_1pct_fpr=mean(["mia", "tpr_at_1pct_fpr"]),
                 tpr_at_01pct_fpr=mean(["mia", "tpr_at_01pct_fpr"]),
                 score=per_site[0]["mia"].get("score")),
    )
    m0 = new_model(fed)
    record = record_base(args, fed, m0, "local", name=name, local_epochs=None, fp16=False,
                         noise=None, mu=0.0, agg=None, history=[],
                         comm=dict(up_mb=0.0, down_mb=0.0, total_mb=0.0, what_is_sent="nothing"),
                         final=final,
                         per_site=[{k: f[k] for k in ("test", "sites", "mia", "own_site_acc")}
                                   for f in per_site], train_seconds=secs)
    save_run(args.out, name, record)
    print(f"[{name}] mean test macro-F1 {final['test']['macro_f1']:.3f} | worst own-site acc "
          f"{final['sites']['worst']:.3f} | {secs:.0f}s")


if __name__ == "__main__":
    main()
