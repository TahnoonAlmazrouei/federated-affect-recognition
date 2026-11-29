"""FedAvg with differentially private training at every site (DP-SGD, Abadi et al., 2016).

    python -m fedfer.dp_fedavg --backbone clip_b16 --labels ferplus --alpha 0.5 --epsilon 3
    python -m fedfer.dp_fedavg ... --epsilon inf     # same code, clipping only, no noise

Each site trains the shared linear head with DP-SGD on its own faces: Poisson-sampled
batches, every face's gradient clipped to norm C, Gaussian noise of std sigma*C added to the
sum. sigma is chosen with Opacus's RDP accountant so that, over all rounds, each site's
training satisfies (epsilon, delta)-DP for any one face in that site's data. The server and
the other sites only ever see the noisy updates, so the guarantee holds against them too
(post-processing). Everything else the server uses (feature scaling, class weights, best
round, temperature) comes from the public PublicTest split and costs no privacy.

Only the linear head (the clip_b16 / dinov2_s feature models) is supported: its per-face
gradients have a closed form, so DP-SGD runs in seconds without extra libraries in the loop.
"""
import copy
import math
import time

import torch
import torch.nn.functional as F

from .engine import (base_parser, basic_metrics, cosine_lr, final_eval, fmt_alpha,
                     make_federation, model_mb, new_model, predict, record_base, resolve,
                     run_exists, run_prefix, save_run, set_seed, shared_state, summary_line)
from .model import FEATURE_MODELS


def noise_multiplier(epsilon: float, delta: float, q: float, steps: int) -> float:
    if math.isinf(epsilon):
        return 0.0
    from opacus.accountants.utils import get_noise_multiplier
    return float(get_noise_multiplier(target_epsilon=epsilon, target_delta=delta,
                                      sample_rate=q, steps=steps, accountant="rdp"))


def spent_epsilon(sigma: float, delta: float, q: float, steps: int) -> float:
    if sigma == 0:
        return float("inf")
    from opacus.accountants import RDPAccountant
    acc = RDPAccountant()
    acc.history = [(sigma, q, steps)]
    return float(acc.get_epsilon(delta))


def dp_local_train(head, x, y, epochs, lr, class_w, q, sigma, clip, gen):
    """DP-SGD on a linear head. Per-face gradient of the weighted cross-entropy:
    dW_i = w_{y_i} (softmax_i - onehot_i) x_i^T, db_i = w_{y_i} (softmax_i - onehot_i)."""
    W, b = head.classifier.weight, head.classifier.bias
    n = x.shape[0]
    steps = max(1, round(epochs / q))
    expected = q * n
    mom_W, mom_b = torch.zeros_like(W), torch.zeros_like(b)
    losses = []
    with torch.no_grad():
        for _ in range(steps):
            take = torch.rand(n, generator=gen, device=x.device) < q        # Poisson sampling
            xb, yb = x[take], y[take]
            gW, gb = torch.zeros_like(W), torch.zeros_like(b)
            if xb.shape[0] > 0:
                if xb.dim() == 3:                                            # original or mirror
                    view = torch.randint(0, xb.shape[1], (xb.shape[0],), generator=gen,
                                         device=x.device)
                    xb = xb[torch.arange(xb.shape[0], device=x.device), view]
                logits = xb @ W.T + b
                err = torch.softmax(logits, 1)
                err[torch.arange(len(yb)), yb] -= 1.0
                err = err * class_w[yb][:, None]
                # per-face gradient norm without building the [B, K, D] tensor
                norm = torch.sqrt((err ** 2).sum(1) * ((xb ** 2).sum(1) + 1.0))
                scale = torch.clamp(clip / (norm + 1e-12), max=1.0)[:, None]
                err = err * scale
                gW, gb = err.T @ xb, err.sum(0)
                losses.append(float(F.cross_entropy(logits, yb, weight=class_w)))
            if sigma > 0:
                gW = gW + torch.randn(gW.shape, generator=gen, device=x.device) * sigma * clip
                gb = gb + torch.randn(gb.shape, generator=gen, device=x.device) * sigma * clip
            gW, gb = gW / expected, gb / expected
            mom_W.mul_(0.9).add_(gW)
            mom_b.mul_(0.9).add_(gb)
            W.sub_(lr * mom_W)
            b.sub_(lr * mom_b)
    return sum(losses) / max(len(losses), 1), steps


def run_dp_fedavg(fed, rounds, local_epochs, lr, batch, seed, epsilon, delta, clip,
                  verbose=True):
    set_seed(seed)
    gen = torch.Generator(device=fed.site_x[0].device).manual_seed(seed)
    head = new_model(fed)
    g = shared_state(head)
    sizes = torch.tensor(fed.sizes, dtype=torch.float32)
    weights = (sizes / sizes.sum()).tolist()
    mb = model_mb(head, 4)
    # the same sampling rate and number of steps at every site (sites differ in size)
    q = [min(1.0, batch / n) for n in fed.sizes]
    site_steps = [rounds * max(1, round(local_epochs / qk)) for qk in q]
    sigmas = [noise_multiplier(epsilon, delta, qk, s) for qk, s in zip(q, site_steps)]
    if verbose:
        print(f"  DP-SGD: epsilon {epsilon}, delta {delta}, clip {clip}, expected batch "
              f"{batch}; noise multiplier per site {[round(s, 3) for s in sigmas]}", flush=True)

    history, best, best_g, cum = [], -1.0, None, 0.0
    for rnd in range(rounds):
        lr_t = cosine_lr(rnd, rounds, lr)
        new, losses = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in g.items()}, []
        for k in range(fed.n_sites):
            head.load_state_dict(g, strict=False)
            loss, _ = dp_local_train(head, fed.site_x[k], fed.site_y[k], local_epochs, lr_t,
                                     fed.class_weights, q[k], sigmas[k], clip, gen)
            losses.append(loss)
            sd = shared_state(head)
            for n_ in new:
                new[n_] += weights[k] * (sd[n_].float() - g[n_].float())
        for n_ in g:
            g[n_] = (g[n_].float() + new[n_]).to(g[n_].dtype)
        head.load_state_dict(g, strict=False)
        cum += 2 * mb * fed.n_sites
        val = basic_metrics(predict(head, fed.val_x), fed.val_y)
        history.append(dict(round=rnd + 1, val_macro_f1=val["macro_f1"], val_acc=val["acc"],
                            train_loss=sum(losses) / len(losses), comm_mb=cum,
                            up_mb=cum / 2, down_mb=cum / 2))
        if val["macro_f1"] > best:
            best, best_g = val["macro_f1"], copy.deepcopy(g)
        if verbose:
            print(f"  round {rnd + 1:02d}  loss {history[-1]['train_loss']:.3f}  val macro-F1 "
                  f"{val['macro_f1']:.3f}", flush=True)
    head.load_state_dict(best_g, strict=False)
    dp = dict(epsilon_target=epsilon, delta=delta, clip=clip, expected_batch=batch,
              sample_rate=q, steps=site_steps, noise_multiplier=sigmas,
              epsilon_spent=[spent_epsilon(s, delta, qk, st)
                             for s, qk, st in zip(sigmas, q, site_steps)],
              accountant="RDP (Opacus)", unit="one face, per site")
    comm = dict(up_mb=cum / 2, down_mb=cum / 2, total_mb=cum,
                what_is_sent="noisy model updates (DP-SGD at each site)")
    return head, history, comm, dp


def main():
    p = base_parser(__doc__)
    p.add_argument("--local-epochs", type=int, default=5)
    p.add_argument("--epsilon", type=float, default=3.0, help="privacy budget per site; inf = no noise")
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--clip", type=float, default=1.0, help="per-face gradient norm bound C")
    p.add_argument("--dp-batch", type=int, default=256, help="expected DP-SGD batch size")
    p.add_argument("--dp-lr", type=float, default=0.5)
    args = p.parse_args()
    resolve(args)
    if args.backbone not in FEATURE_MODELS:
        raise SystemExit("DP-SGD is implemented for the linear-head models (clip_b16, dinov2_s).")
    args.lr, args.batch = args.dp_lr, args.dp_batch
    eps_txt = "inf" if math.isinf(args.epsilon) else f"{args.epsilon:g}"
    name = (f"{run_prefix(args)}dpfedavg_eps{eps_txt}_a{fmt_alpha(args.alpha)}"
            f"_E{args.local_epochs}_lr{args.lr:g}_s{args.seed}")
    if run_exists(args.out, name):
        return print(f"[{name}] already done, skipping")
    fed = make_federation(args)
    t0 = time.time()
    head, history, comm, dp = run_dp_fedavg(fed, args.rounds, args.local_epochs, args.lr,
                                            args.batch, args.seed, args.epsilon, args.delta,
                                            args.clip)
    secs = time.time() - t0
    px, py = fed.pooled()
    final = final_eval(head, fed, px, py, args.seed)
    record = record_base(args, fed, head, "dp_fedavg", name=name, local_epochs=args.local_epochs,
                         fp16=False, noise=None, mu=0.0, agg="size", dp=dp, history=history,
                         comm=comm, final=final, train_seconds=secs)
    save_run(args.out, name, record, head, fed)
    print(summary_line(name, final, secs) + f" | epsilon {eps_txt}")


if __name__ == "__main__":
    main()
