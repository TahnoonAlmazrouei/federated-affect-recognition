"""Baseline: centralized training. Every site uploads its face images to one server.

    python -m fedfer.central --backbone resnet18 --labels ferplus --rounds 60 --seed 0

--rounds is the number of epochs here. For a fair comparison run_all.py gives centralized
training the same number of passes over the data as the federated runs (rounds x local epochs),
and keeps the epoch with the best PublicTest score.
"""
import copy
import time

from .engine import (base_parser, basic_metrics, cosine_lr, final_eval, make_federation,
                     new_model, personalize_eval, predict, record_base, resolve, run_exists,
                     run_prefix, save_run, set_seed, shared_state, summary_line, train_epochs)


def run_central(fed, rounds: int, lr: float, batch: int, seed: int, opt: str = "sgd",
                verbose: bool = True):
    set_seed(seed)
    model = new_model(fed)
    x, y = fed.pooled()
    raw_mb = fed.meta["raw_face_mb"]  # the server receives every face image once (1 byte/pixel)
    history, best, best_state = [], -1.0, None
    for ep in range(rounds):
        loss = train_epochs(model, x, y, 1, cosine_lr(ep, rounds, lr), fed.class_weights, batch,
                            opt)
        val = basic_metrics(predict(model, fed.val_x), fed.val_y)
        history.append(dict(round=ep + 1, val_macro_f1=val["macro_f1"], val_acc=val["acc"],
                            train_loss=loss, comm_mb=raw_mb))
        if val["macro_f1"] > best:
            best, best_state = val["macro_f1"], copy.deepcopy(shared_state(model))
        if verbose:
            print(f"  epoch {ep + 1:02d}  loss {loss:.3f}  val macro-F1 {val['macro_f1']:.3f}",
                  flush=True)
    model.load_state_dict(best_state, strict=False)
    comm = dict(up_mb=raw_mb, down_mb=0.0, total_mb=raw_mb, what_is_sent="raw face images")
    return model, history, comm


def main():
    args = resolve(base_parser(__doc__).parse_args())
    name = f"{run_prefix(args)}central_s{args.seed}"
    if run_exists(args.out, name):
        return print(f"[{name}] already done, skipping")
    fed = make_federation(args)
    t0 = time.time()
    model, history, comm = run_central(fed, args.rounds, args.lr, args.batch, args.seed, args.opt)
    secs = time.time() - t0
    px, py = fed.pooled()
    final = final_eval(model, fed, px, py, args.seed)
    if args.personalize:
        final["personalized"] = personalize_eval(model, fed, args.personalize)
    record = record_base(args, fed, model, "central", name=name, local_epochs=None, fp16=False,
                         noise=None, mu=0.0, agg=None, history=history, comm=comm, final=final,
                         train_seconds=secs)
    save_run(args.out, name, record, model, fed)
    print(summary_line(name, final, secs))


if __name__ == "__main__":
    main()
