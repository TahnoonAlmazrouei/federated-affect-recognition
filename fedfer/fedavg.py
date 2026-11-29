"""Our method: FedAvg (McMahan et al., 2017), written by hand, plus its variants.

Each round: the server sends the shared part of the global model to every site, each site
trains on its own faces for E local epochs, sends back only its update, and the server
averages the updates. Face images never leave a site. Only model.shared_keys() travel:
all trainable parameters (+ BatchNorm statistics); frozen pretrained weights stay put.

    python -m fedfer.fedavg --backbone resnet18 --labels ferplus --alpha 0.5 --local-epochs 2
    python -m fedfer.fedavg ... --fp16              # compressed uploads
    python -m fedfer.fedavg ... --noise 0.005       # clipped + noisy updates
    python -m fedfer.fedavg ... --mu 0.01           # FedProx
    python -m fedfer.fedavg ... --agg uniform       # every site counts equally
"""
import copy
import time

import torch

from .engine import (base_parser, basic_metrics, cosine_lr, final_eval, fmt_alpha,
                     make_federation, model_mb, new_model, personalize_eval, predict,
                     record_base, resolve, run_exists, run_prefix, save_run, set_seed,
                     shared_state, summary_line, train_epochs)


def run_fedavg(fed, rounds: int, local_epochs: int, lr: float, batch: int, seed: int,
               opt: str = "sgd", fp16: bool = False, noise: float | None = None,
               mu: float = 0.0, agg: str = "size", on_round=None, verbose: bool = True):
    """Returns (best global model, per-round history, communication summary).

    fp16  : sites upload their update in 16-bit floats (half the upload size).
    noise : None = plain FedAvg. A number z >= 0 turns on update clipping (to the median
            update norm of the round) plus Gaussian noise of std z * clip / n_sites on the
            average. DP-inspired; no formal (epsilon, delta) is claimed for it.
    mu    : > 0 turns FedAvg into FedProx (proximal term during local training).
    agg   : "size" weights each site by its number of images (standard FedAvg);
            "uniform" gives every site the same weight.
    """
    set_seed(seed)
    model = new_model(fed)                 # one working copy, reused by every site in turn
    g = shared_state(model)                # the global shared state the server holds
    device = next(model.parameters()).device
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    if agg == "uniform":
        weights = torch.full((fed.n_sites,), 1.0 / fed.n_sites, device=device)
    else:
        sizes = torch.tensor(fed.sizes, dtype=torch.float32, device=device)
        weights = sizes / sizes.sum()
    down_mb = model_mb(model, 4)
    up_mb = model_mb(model, 2 if fp16 else 4)

    history, best, best_g, cum_up, cum_down = [], -1.0, None, 0.0, 0.0
    for rnd in range(rounds):
        lr_t = cosine_lr(rnd, rounds, lr)
        updates, norms, losses = [], [], []
        for k in range(fed.n_sites):
            model.load_state_dict(g, strict=False)                 # download
            ref = [g[n] for n in trainable] if mu > 0 else None
            losses.append(train_epochs(model, fed.site_x[k], fed.site_y[k], local_epochs, lr_t,
                                       fed.class_weights, batch, opt, mu, ref))
            sd = model.state_dict()
            delta = {n: sd[n].detach().float() - g[n].float() for n in g}
            if fp16:
                delta = {n: d.half().float() for n, d in delta.items()}
            updates.append(delta)                                    # upload (update only)
            norms.append(torch.sqrt(sum((d ** 2).sum() for d in delta.values())))
        cum_up += up_mb * fed.n_sites
        cum_down += down_mb * fed.n_sites

        clip = None
        if noise is not None:
            clip = torch.stack(norms).median()
            for delta, nrm in zip(updates, norms):
                scale = torch.clamp(clip / (nrm + 1e-12), max=1.0)
                for n in delta:
                    delta[n] = delta[n] * scale

        for n in g:                                                  # weighted average
            avg = sum(w * u[n] for w, u in zip(weights, updates))
            if noise:
                avg = avg + torch.randn_like(avg) * (noise * clip / fed.n_sites)
            g[n] = (g[n].float() + avg).to(g[n].dtype)
        model.load_state_dict(g, strict=False)

        val = basic_metrics(predict(model, fed.val_x), fed.val_y)
        row = dict(round=rnd + 1, val_macro_f1=val["macro_f1"], val_acc=val["acc"],
                   train_loss=float(sum(losses) / len(losses)), comm_mb=cum_up + cum_down,
                   up_mb=cum_up, down_mb=cum_down)
        history.append(row)
        if val["macro_f1"] > best:
            best, best_g = val["macro_f1"], copy.deepcopy(g)
        if verbose:
            print(f"  round {rnd + 1:02d}  loss {row['train_loss']:.3f}  val macro-F1 "
                  f"{val['macro_f1']:.3f}  sent so far {row['comm_mb']:.2f} MB", flush=True)
        if on_round is not None:
            on_round(row, model)

    model.load_state_dict(best_g, strict=False)
    comm = dict(up_mb=cum_up, down_mb=cum_down, total_mb=cum_up + cum_down,
                what_is_sent="model updates (trainable parameters only)")
    return model, history, comm


def run_name(args) -> str:
    method = f"fedprox_mu{args.mu:g}" if args.mu > 0 else "fedavg"
    name = f"{run_prefix(args)}{method}_a{fmt_alpha(args.alpha)}_E{args.local_epochs}"
    if args.agg == "uniform":
        name += "_uniform"
    if args.fp16:
        name += "_fp16"
    if args.noise is not None:
        name += f"_noise{args.noise:g}"
    return f"{name}_s{args.seed}"


def main():
    p = base_parser(__doc__)
    p.add_argument("--local-epochs", type=int, default=None, help="default depends on the model")
    p.add_argument("--fp16", action="store_true", help="upload updates in 16-bit floats")
    p.add_argument("--noise", type=float, default=None,
                   help="noise multiplier z; turns on clipping. 0 = clipping only")
    p.add_argument("--mu", type=float, default=0.0, help="FedProx proximal weight (0 = FedAvg)")
    p.add_argument("--agg", default="size", choices=["size", "uniform"],
                   help="weight sites by size (standard) or equally")
    args = p.parse_args()
    resolve(args)
    if args.local_epochs is None:
        from .model import DEFAULTS
        args.local_epochs = DEFAULTS.get(args.backbone, DEFAULTS["cnn"])["local_epochs"]
    name = run_name(args)
    if run_exists(args.out, name):
        return print(f"[{name}] already done, skipping")
    fed = make_federation(args)
    t0 = time.time()
    model, history, comm = run_fedavg(fed, args.rounds, args.local_epochs, args.lr, args.batch,
                                      args.seed, args.opt, fp16=args.fp16, noise=args.noise,
                                      mu=args.mu, agg=args.agg)
    secs = time.time() - t0
    px, py = fed.pooled()
    final = final_eval(model, fed, px, py, args.seed)
    if args.personalize:
        final["personalized"] = personalize_eval(model, fed, args.personalize)
    record = record_base(args, fed, model, "fedprox" if args.mu > 0 else "fedavg", name=name,
                         local_epochs=args.local_epochs, fp16=args.fp16, noise=args.noise,
                         mu=args.mu, agg=args.agg, history=history, comm=comm, final=final,
                         train_seconds=secs)
    save_run(args.out, name, record, model, fed)
    print(summary_line(name, final, secs))


if __name__ == "__main__":
    main()
