"""Turns <out>/runs/*.json into the tables, hypothesis verdicts and figures for the report.

    python -m fedfer.report --out results_v3
Writes <out>/summary.md, <out>/tables/*.csv and <out>/figures/*.png.
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# colours: fixed order, validated for colour-blind separation; grey = centralized reference
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SKEW_NAME = {100.0: "even (α=100)", 0.5: "moderate (α=0.5)", 0.1: "strong (α=0.1)"}
DISPLAY = {"cnn": "Small CNN (from scratch)", "resnet18": "ResNet-18 (ImageNet, full fine-tune)",
           "clip_b16": "CLIP ViT-B/16 + linear head", "dinov2_s": "DINOv2 ViT-S/14 + linear head",
           "clip_b16_lora": "CLIP ViT-B/16 + LoRA", "random": "Stand-in head (test only)"}
SHORT = {"cnn": "Small CNN", "resnet18": "ResNet-18", "clip_b16": "CLIP head",
         "dinov2_s": "DINOv2 head", "clip_b16_lora": "CLIP LoRA", "random": "Stand-in head"}
MODEL_ORDER = ["clip_b16", "dinov2_s", "random", "clip_b16_lora", "resnet18", "cnn"]
MODEL_COLOR = {"resnet18": BLUE, "clip_b16_lora": AQUA, "cnn": YELLOW}   # heads: ORANGE
METHOD_ORDER = {"central": 0, "local": 1, "fedavg": 2, "fedprox": 3}
DP_RUNS = []   # DP-SGD runs (fedfer.dp_fedavg), reported in their own section
MU = {}   # FedProx mu chosen on PublicTest per model (mu_choice_<model>.json)

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "lines.linewidth": 2, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 200,
})


# --------------------------------------------------------------------------- loading
def model_id(r):
    lab = r.get("labels", "fer")
    return r.get("model", "cnn") + ("" if lab == "fer" else f"|{lab}")


def base_model(mid):
    return mid.split("|")[0]


def name_of(mid, short=False):
    b = base_model(mid)
    n = (SHORT if short else DISPLAY).get(b, b)
    lab = mid.split("|")[1] if "|" in mid else "fer"
    return n if short else n + {"fer": " · FER2013 labels", "ferplus": " · FER+ (8 classes)",
                                "ferplus7": " · FER+ (7 classes)"}.get(lab, "")


def color_of(mid):
    return MODEL_COLOR.get(base_model(mid), ORANGE)


def key_of(r):
    return (model_id(r), r["method"], float(r["alpha"]), r["local_epochs"], bool(r["fp16"]),
            r["noise"], float(r.get("mu", 0.0) or 0.0), r.get("agg") or "size")


def load_runs(out):
    groups = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(out, "runs", "*.json"))):
        with open(path) as f:
            r = json.load(f)
        r["data"].setdefault("raw_face_mb", r["data"]["n_train"] * 48 * 48 / 1e6)
        r.setdefault("classes", ["angry", "disgust", "fear", "happy", "sad", "surprise",
                                 "neutral"])
        if r["method"] == "dp_fedavg":
            DP_RUNS.append(r)
            continue
        groups[key_of(r)].append(r)
    return groups


def study_models(groups):
    ms = {k[0] for k in groups if k[1] in ("fedavg", "fedprox")}
    return sorted(ms, key=lambda m: (MODEL_ORDER.index(base_model(m))
                                     if base_model(m) in MODEL_ORDER else 99, m))


def label_of(key):
    _, method, alpha, e, fp16, noise, mu, agg = key
    if method == "central":
        return "Centralized (baseline)"
    if method == "local":
        return f"Local-only, {SKEW_NAME.get(alpha, alpha)}"
    s = (f"FedProx (μ={mu:g})" if method == "fedprox" else "FedAvg") + \
        f", {SKEW_NAME.get(alpha, alpha)}, E={e}"
    chosen = MU.get(base_model(key[0]))
    if method == "fedprox" and chosen is not None and abs(mu - chosen) > 1e-12:
        s += " (μ search only)"
    if agg == "uniform":
        s += ", uniform weights"
    if fp16:
        s += ", fp16 uploads"
    if noise is not None:
        s += ", clip only" if noise == 0 else f", clip + noise z={noise:g}"
    return s


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals))


def pm(vals, scale=100.0, digits=1):
    vals = [v for v in vals if v is not None]
    m, s = ms(vals)
    if m is None:
        return "–"
    return f"{m * scale:.{digits}f}" if len(vals) < 2 else f"{m * scale:.{digits}f} ± {s * scale:.{digits}f}"


def fmt_mb(v):
    if v is None:
        return "–"
    if v >= 1000:
        return f"{v / 1000:.1f} GB"
    return f"{v:.0f} MB" if v >= 10 else f"{v:.2f} MB"


def sort_key(key):
    mid, method, alpha, e, fp16, noise, mu, agg = key
    extra = fp16 or noise is not None
    rank = (5 if extra else 4 if agg == "uniform" else METHOD_ORDER[method])
    return (rank, -alpha, e or 0, fp16, -1 if noise is None else noise, mu)


def get(groups, mid, method, alpha=0.5, *, fp16=False, noise=None, agg="size", e=None):
    hits = [k for k in groups if k[0] == mid and k[1] == method and
            (method in ("central",) or k[2] == float(alpha)) and k[4] == fp16 and k[5] == noise
            and k[7] == agg and (e is None or k[3] == e)]
    if method == "central":
        hits = [k for k in groups if k[0] == mid and k[1] == "central"]
    if method == "fedprox" and base_model(mid) in MU:
        chosen = [k for k in hits if abs(k[6] - MU[base_model(mid)]) < 1e-12]
        hits = chosen or hits
    if not hits:
        return None
    hits.sort(key=lambda k: -(k[3] or 0))
    return groups[hits[0]]


def f1(rs):
    return ms([r["final"]["test"]["macro_f1"] for r in rs]) if rs else (None, None)


def worst(rs, personalized=False):
    if not rs:
        return (None, None)
    key = "personalized" if personalized else "sites"
    return ms([r["final"][key]["worst"] for r in rs if key in r["final"]])


def mb_to_target(run, central_by_seed, frac=0.95):
    c = central_by_seed.get(run["seed"])
    if c is None or not run["history"]:
        return None
    target = frac * max(h["val_macro_f1"] for h in c["history"])
    for h in run["history"]:
        if h["val_macro_f1"] >= target:
            return h["comm_mb"]
    return None


def central_on_mix(groups, mid, alpha):
    """The centralized model's accuracy on each site's emotion mix at this alpha (same seeds):
    separates how much of the site gap is the mix itself and how much is federation."""
    cen = {r["seed"]: r for r in (get(groups, mid, "central") or [])}
    fed = {r["seed"]: r for r in (get(groups, mid, "fedavg", alpha) or [])}
    worsts, gaps = [], []
    for s in cen:
        if s in fed:
            acc = np.array(fed[s]["site_label_mix"]) @ np.array(cen[s]["final"]["test"]["recall"])
            worsts.append(acc.min())
            gaps.append(acc.max() - acc.min())
    return ms(worsts), ms(gaps)


# --------------------------------------------------------------------------- tables
T_ACC = ["Setting", "Seeds", "Macro-F1 (%)", "95% CI (seed 0)", "Accuracy (%)", "Total data sent",
         "Data sent to reach 95% of centralized", "Train time (min)"]
T_FAIR = ["Setting", "Worst site (%)", "Site gap (pts)", "Personalized worst site (%)",
          "Personalized gap (pts)", "Personalized mean (%)"]
T_PRIV = ["Setting", "MIA AUC", "TPR @ 1% FPR (%)", "TPR @ 0.1% FPR (%)", "ECE (%)",
          "Answered (%)", "Acc. when answered (%)"]


def model_tables(groups, mid):
    central = {r["seed"]: r for r in (get(groups, mid, "central") or [])}
    acc_rows, fair_rows, priv_rows = [], [], []
    for key in sorted([k for k in groups if k[0] == mid], key=sort_key):
        rs = groups[key]
        f = [r["final"] for r in rs]
        fed = key[1] in ("fedavg", "fedprox")
        reach = [mb_to_target(r, central) for r in rs] if fed else []
        got = [v for v in reach if v is not None]
        reach_txt = "–" if not fed else ("not reached" if not got else fmt_mb(np.mean(got)) +
                                          ("" if len(got) == len(reach) else
                                           f" ({len(got)}/{len(reach)} seeds)"))
        r0 = sorted(rs, key=lambda r: r["seed"])[0]
        ci = r0["final"]["test"].get("ci95", {}).get("macro_f1")
        acc_rows.append([label_of(key), len(rs), pm([x["test"]["macro_f1"] for x in f]),
                         f"{ci[0] * 100:.1f}–{ci[1] * 100:.1f}" if ci else "–",
                         pm([x["test"]["acc"] for x in f]),
                         fmt_mb(np.mean([r["comm"]["total_mb"] for r in rs])), reach_txt,
                         f"{np.mean([r['train_seconds'] for r in rs]) / 60:.1f}"])
        pers = [x.get("personalized") for x in f]
        fair_rows.append([label_of(key), pm([x["sites"]["worst"] for x in f]),
                          pm([x["sites"]["gap"] for x in f]),
                          pm([p["worst"] if p else None for p in pers]),
                          pm([p["gap"] if p else None for p in pers]),
                          pm([p["mean"] if p else None for p in pers])])
        priv_rows.append([label_of(key), pm([x["mia"]["auc"] for x in f], 1.0, 3),
                          pm([x["mia"].get("tpr_at_1pct_fpr") for x in f], 100, 2),
                          pm([x["mia"].get("tpr_at_01pct_fpr") for x in f], 100, 2),
                          pm([x["confidence"]["ece_calibrated"] for x in f]),
                          pm([x["confidence"].get("coverage") for x in f]),
                          pm([x["confidence"].get("selective_acc") for x in f])])
    return acc_rows, fair_rows, priv_rows


def headline_rows(groups, models):
    header = ["Model", "Trained values that travel", "Centralized F1 (%)",
              "FedAvg F1, α=0.5 (%)", "FedAvg F1, α=0.1 (%)", "Data sent (FedAvg, α=0.5)",
              "Worst site α=0.1: FedAvg → personalized (%)"]
    rows = []
    for mid in models:
        a = get(groups, mid, "fedavg", 0.5)
        b = get(groups, mid, "fedavg", 0.1)
        any_r = next(r for k, rs in groups.items() if k[0] == mid for r in rs)
        w0, _ = worst(b)
        w1, _ = worst(b, personalized=True)
        rows.append([name_of(mid, True), f"{any_r['n_params']:,}",
                     pm([r["final"]["test"]["macro_f1"] for r in get(groups, mid, "central") or []]),
                     pm([r["final"]["test"]["macro_f1"] for r in a or []]),
                     pm([r["final"]["test"]["macro_f1"] for r in b or []]),
                     fmt_mb(np.mean([r["comm"]["total_mb"] for r in a])) if a else "–",
                     f"{w0 * 100:.1f} → {w1 * 100:.1f}" if w0 is not None and w1 is not None
                     else "–"])
    return header, rows


def md_table(header, rows):
    lines = ["| " + " | ".join(map(str, header)) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(lines)


def write_csv(out, name, header, rows):
    os.makedirs(os.path.join(out, "tables"), exist_ok=True)
    with open(os.path.join(out, "tables", name), "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([header] + rows)


# --------------------------------------------------------------------------- hypotheses
def _spread(s, n, unit="pts"):
    return "1 seed" if n < 2 else f"seed std {s * 100:.1f} {unit}".rstrip()


def _diff_verdict(a_rs, b_rs, label_better, label_same="No clear difference",
                  label_worse="Not supported", key=lambda r: r["final"]["test"]["macro_f1"]):
    """Paired by seed (same seed = same data split). Supported if the mean paired difference
    is positive and larger than its standard deviation across seeds."""
    a = {r["seed"]: key(r) for r in a_rs}
    b = {r["seed"]: key(r) for r in b_rs}
    seeds = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in seeds])
    if len(d) == 0:
        return None, None, None
    m, s = float(d.mean()), float(d.std())
    _diff_verdict.n = len(d)
    if len(d) < 2:
        v = "Direction only (1 seed)" if m > 0 else label_worse
    else:
        v = label_better if m > max(s, 1e-9) else (label_same if m > -max(s, 1e-9) else
                                                  label_worse)
    return v, m, s


def hypotheses(groups, models):
    out = []
    for mid in models:
        t = name_of(mid, True)
        cen = get(groups, mid, "central")
        even = get(groups, mid, "fedavg", 100)
        mod, strong = get(groups, mid, "fedavg", 0.5), get(groups, mid, "fedavg", 0.1)
        if cen and even:
            gap = (f1(cen)[0] - f1(even)[0]) * 100
            out.append(f"**H1 · {t} (compute-matched: FedAvg on an even split within 2 points of "
                       f"centralized).** {'Supported' if gap <= 2 else 'Not supported'}: "
                       f"{abs(gap):.1f} pts {'below' if gap >= 0 else 'above'} centralized "
                       f"({f1(cen)[0] * 100:.1f}).")
        if even and mod and strong:
            v = [f1(x)[0] * 100 for x in (even, mod, strong)]
            mono = v[0] >= v[1] >= v[2]
            out.append(f"**H2 · {t} (accuracy falls as skew grows).** "
                       f"{'Supported' if mono else 'Not fully supported'}: "
                       f"{v[0]:.1f} → {v[1]:.1f} → {v[2]:.1f} macro-F1 "
                       f"(drop {v[0] - v[2]:.1f} pts from even to strong).")
        uni = get(groups, mid, "fedavg", 0.1, agg="uniform")
        if uni and strong:
            v, m, s = _diff_verdict(uni, strong, "Supported",
                                    key=lambda r: r["final"]["sites"]["worst"])
            vf, mf, _ = _diff_verdict(uni, strong, "higher", "about the same", "lower")
            out.append(f"**H4 · {t} (equal site weights raise the worst site under strong skew)."
                       f"** {v}: worst-site accuracy {m * 100:+.1f} pts"
                       + ("" if _diff_verdict.n < 2 else f" (seed std {s * 100:.1f})") + "; "
                       f"overall macro-F1 {mf * 100:+.1f} pts.")
        if strong and any("personalized" in r["final"] for r in strong):
            w0, w1 = worst(strong)[0], worst(strong, personalized=True)[0]
            d = np.array([r["final"]["personalized"]["worst"] - r["final"]["sites"]["worst"]
                          for r in strong])
            ok = d.mean() > max(d.std(), 1e-9)
            out.append(f"**H5 · {t} (personalization raises the worst site under strong skew).** "
                       f"{'Supported' if ok else 'Not supported'}: worst site {w0 * 100:.1f}% → "
                       f"{w1 * 100:.1f}% ({d.mean() * 100:+.1f} pts, {_spread(d.std(), len(d), '')}).")
        for a in (0.1, 0.5):
            prox = get(groups, mid, "fedprox", a)
            base = get(groups, mid, "fedavg", a)
            if prox and base:
                v, m, s = _diff_verdict(prox, base, "Supported")
                out.append(f"**H6 · {t}, {SKEW_NAME[a]} (tuned FedProx beats FedAvg).** {v}: "
                           f"{m * 100:+.1f} pts macro-F1 ("
                           + ("" if _diff_verdict.n < 2 else f"seed std {s * 100:.1f}; ")
                           + f"μ = {prox[0]['mu']:g}).")
        r16, r32 = get(groups, mid, "fedavg", 0.5, fp16=True), mod
        if r16 and r32:
            up16 = np.mean([r["comm"]["up_mb"] for r in r16])
            up32 = np.mean([r["comm"]["up_mb"] for r in r32])
            loss = (f1(r32)[0] - f1(r16)[0]) * 100
            out.append(f"**H7 · {t} (fp16 halves the upload with < 1 point loss).** "
                       f"{'Supported' if loss < 1.0 else 'Not supported'}: upload "
                       f"{fmt_mb(up32)} → {fmt_mb(up16)}, macro-F1 change {-loss:+.1f} pts.")
    # H3: communication across models
    rows = []
    for mid in models:
        a = get(groups, mid, "fedavg", 0.5)
        cen = {r["seed"]: r for r in (get(groups, mid, "central") or [])}
        if a:
            got = [mb_to_target(r, cen) for r in a]
            got = [g for g in got if g is not None]
            rows.append((name_of(mid, True), f1(a)[0] * 100,
                         np.mean([r["comm"]["total_mb"] for r in a]),
                         np.mean(got) if got else None, base_model(mid)))
    if len(rows) > 1:
        txt = "; ".join(f"{n}: {f:.1f} macro-F1 for {fmt_mb(mb)}"
                        + (f" (95% of its centralized score after {fmt_mb(t)})" if t else "")
                        for n, f, mb, t, _ in rows)
        full = [r for r in rows if r[4] == "resnet18"]
        verdict = "Compare"
        if full:
            _, ff, fmb, _, _ = full[0]
            ok = [r for r in rows if r[4] != "resnet18" and r[1] >= ff - 1 and r[2] <= 0.1 * fmb]
            verdict = ("Supported for " + ", ".join(r[0] for r in ok)) if ok else "Not supported"
        out.insert(0, f"**H3 (adapting a pretrained model through few trainable values matches "
                      f"full fine-tuning, within 1 point, for under 10% of its communication).** "
                      f"{verdict}. {txt}. Uploading the raw faces once instead: "
                      f"{fmt_mb(next(iter(groups.values()))[0]['data']['raw_face_mb'])}.")
    import re
    out.sort(key=lambda t: int(re.match(r"\*\*H(\d)", t).group(1)))
    return out or ["Not enough runs yet to check the hypotheses."]


# --------------------------------------------------------------------------- figures
def save(fig, out, name):
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figures", name), bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def legend_below(ax, n):
    ax.legend(loc="upper center", ncols=min(n, 4), bbox_to_anchor=(0.5, -0.16))


def curve(rs, field="val_macro_f1"):
    n = min(len(r["history"]) for r in rs)
    arr = np.array([[h[field] for h in r["history"][:n]] for r in rs])
    return arr.mean(0), arr.std(0)


def slug(mid):
    return mid.replace("|", "_")


def bars(ax, groups_vals, names, colors, xt):
    width = 0.8 / len(names)
    for i, (name, color) in enumerate(zip(names, colors)):
        means = [np.nan if v[i][0] is None else v[i][0] * 100 for v in groups_vals]
        stds = [0 if v[i][1] is None else v[i][1] * 100 for v in groups_vals]
        pos = np.arange(len(groups_vals)) + (i - (len(names) - 1) / 2) * width
        bs = ax.bar(pos, means, width * 0.92, yerr=stds, color=color, ecolor=INK2, capsize=3,
                    label=name)
        for b, m in zip(bs, means):
            if not np.isnan(m):
                inside = m >= 12
                ax.text(b.get_x() + b.get_width() / 2, 1.5 if inside else m + 1.5, f"{m:.1f}",
                        ha="center", va="bottom", color="white" if inside else INK, fontsize=8,
                        fontweight="bold")
    ax.set_xticks(np.arange(len(groups_vals)), xt)
    ax.set_xlim(-0.5, len(groups_vals) - 0.5)
    ax.grid(axis="x", visible=False)


def fig_skew(groups, out, models):
    models = [m for m in models if get(groups, m, "fedavg", 0.5)]
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(5.6 * len(models), 4.4), squeeze=False,
                             sharey=True)
    for ax, mid in zip(axes[0], models):
        alphas = [a for a in [100.0, 0.5, 0.1] if get(groups, mid, "fedavg", a)]
        vals = [[f1(get(groups, mid, "fedavg", a)), f1(get(groups, mid, "fedprox", a)),
                 f1(get(groups, mid, "fedavg", a, agg="uniform"))] for a in alphas]
        bars(ax, vals, ["FedAvg", "FedProx (tuned μ)", "FedAvg, equal weights"],
             [BLUE, AQUA, ORANGE], [SKEW_NAME[a] for a in alphas])
        c, _ = f1(get(groups, mid, "central"))
        if c is not None:
            ax.axhline(c * 100, color=INK2, linestyle="--", linewidth=1.5)
            ax.text(len(alphas) - 0.5, c * 100 + 1.0, f"Centralized {c * 100:.1f}", ha="right",
                    va="bottom", color=INK2, fontsize=9,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))
        ax.set_title(name_of(mid, True))
        ax.set_xlabel("Label skew across the 5 sites")
        legend_below(ax, 3)
    axes[0][0].set_ylabel("Test macro-F1 (%)")
    axes[0][0].set_ylim(0, 100)
    fig.suptitle("Accuracy under growing label skew (mean ± std over seeds)", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    save(fig, out, "skew.png")


def fig_comm(groups, out, models):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    raw, drawn = None, 0
    for mid in models:
        color = color_of(mid)
        for fp16, ls in ((False, "-"), (True, ":")):
            rs = get(groups, mid, "fedavg", 0.5, fp16=fp16)
            if not rs:
                continue
            m, _ = curve(rs)
            mb, _ = curve(rs, "comm_mb")
            ax.plot(mb, m * 100, color=color, linestyle=ls,
                    label=f"{name_of(mid, True)}, FedAvg" + (", fp16" if fp16 else ""))
            raw = rs[0]["data"]["raw_face_mb"]
            drawn += 1
        cen = get(groups, mid, "central")
        if cen:
            best = np.mean([max(h["val_macro_f1"] for h in r["history"]) for r in cen]) * 100
            raw = cen[0]["data"]["raw_face_mb"]
            ax.scatter([raw], [best], color=color, s=70, zorder=5, marker="D",
                       edgecolor=SURFACE, linewidth=1.5, label=f"{name_of(mid, True)}, centralized")
    if not drawn:
        return plt.close(fig)
    ax.set_xscale("log")
    ax.axvline(raw, color=INK2, linestyle="--", linewidth=1.2)
    ax.text(raw * 1.12, ax.get_ylim()[1] - 1, f"uploading the raw\nfaces once: {raw:.0f} MB",
            color=INK2, fontsize=9, va="top", ha="left",
            bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))
    ax.set_xlabel("Total data sent, upload + download (MB, log scale)")
    ax.set_ylabel("Validation macro-F1 (%)")
    ax.set_title(f"Accuracy bought per MB, {SKEW_NAME[0.5]} skew")
    legend_below(ax, 3)
    save(fig, out, "communication.png")


def fig_fairness(groups, out, models, alpha=0.1):
    models = [m for m in models if get(groups, m, "fedavg", alpha)]
    if not models:
        return
    names = ["Centralized model", "FedAvg", "FedAvg, equal weights", "FedProx",
             "FedAvg + personalization"]
    colors = [INK2, BLUE, ORANGE, AQUA, YELLOW]
    vals = []
    for mid in models:
        (cw, cs), _ = central_on_mix(groups, mid, alpha)
        vals.append([(cw, cs), worst(get(groups, mid, "fedavg", alpha)),
                     worst(get(groups, mid, "fedavg", alpha, agg="uniform")),
                     worst(get(groups, mid, "fedprox", alpha)),
                     worst(get(groups, mid, "fedavg", alpha), personalized=True)])
    fig, ax = plt.subplots(figsize=(max(7, 2.8 * len(models)), 4.4))
    bars(ax, vals, names, colors, [name_of(m, True) for m in models])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Accuracy of the worst-served site (%)")
    ax.set_title(f"Who gets left behind: the worst site under {SKEW_NAME[alpha]} skew")
    ax.legend(loc="upper center", ncols=3, bbox_to_anchor=(0.5, -0.12))
    save(fig, out, "fairness_worst_site.png")


def fig_privacy(groups, out, models):
    pts = []
    for mid in models:
        for label, rs, color in (("centralized", get(groups, mid, "central"), INK2),
                                 ("local-only", get(groups, mid, "local", 0.5), AQUA),
                                 ("FedAvg", get(groups, mid, "fedavg", 0.5), BLUE)):
            if rs:
                pts.append((ms([r["final"]["mia"]["auc"] for r in rs])[0],
                            ms([r["final"]["mia"].get("tpr_at_1pct_fpr") for r in rs])[0],
                            f"{name_of(mid, True)} · {label}", color))
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(7.5, 0.48 * len(pts) + 1.6))
    ys = np.arange(len(pts))[::-1]
    hi = max(0.56, max(p[0] for p in pts) + 0.03)
    lo = min(0.47, min(p[0] for p in pts) - 0.02)
    side = matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData)
    for y, (a, tpr, name, color) in zip(ys, pts):
        ax.plot([0.5, a], [y, y], color=color, linewidth=2, alpha=0.5)
        ax.scatter([a], [y], color=color, s=80, zorder=3, edgecolor=SURFACE, linewidth=2)
        ax.text(1.02, y, f"AUC {a:.3f} · TPR@1%FPR {tpr * 100 if tpr is not None else 0:.1f}%",
                va="center", color=INK2, fontsize=9, transform=side, clip_on=False)
    ax.axvline(0.5, color=AXIS, linestyle="--", linewidth=1.5)
    ax.set_yticks(ys, [p[2] for p in pts])
    ax.set_xlim(lo, hi + 0.01)
    ax.set_ylim(-0.6, len(pts) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Membership-inference AUC (0.5 = attacker is guessing, higher = more leakage)")
    ax.set_title("Privacy risk of each training method")
    save(fig, out, "privacy.png")


def fig_curves(groups, out, mid):
    fig, ax = plt.subplots(figsize=(7, 4))
    series = [(get(groups, mid, "central"), INK2, "Centralized (epochs)", "--")]
    for a, c in zip([100.0, 0.5, 0.1], [BLUE, ORANGE, AQUA]):
        series.append((get(groups, mid, "fedavg", a), c, f"FedAvg, {SKEW_NAME[a]} (rounds)", "-"))
    drawn = 0
    for rs, color, name, ls in series:
        if not rs or not rs[0]["history"]:
            continue
        m, s = curve(rs)
        x = np.linspace(0, 1, len(m))
        ax.plot(x * 100, m * 100, color=color, label=name, linestyle=ls)
        ax.fill_between(x * 100, (m - s) * 100, (m + s) * 100, color=color, alpha=0.15,
                        linewidth=0)
        drawn += 1
    if drawn < 2:
        return plt.close(fig)
    ax.set_xlabel("Training progress (% of the same total compute)")
    ax.set_ylabel("Validation macro-F1 (%)")
    ax.set_title(f"{name_of(mid, True)}: learning curves (compute-matched)")
    legend_below(ax, 2)
    save(fig, out, f"curves_{slug(mid)}.png")


def fig_confusion(run, out, mid):
    classes = run["classes"]
    cm = np.array(run["final"]["test"]["cm"], dtype=float)
    cm = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    ax.grid(False)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > 55 else INK)
    ax.set_xticks(range(len(classes)), classes, rotation=40, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{name_of(mid, True)}, FedAvg: % of each true class")
    save(fig, out, f"confusion_{slug(mid)}.png")


def fig_reliability(run, out, mid):
    conf = run["final"]["confidence"]
    pts = np.array(conf["reliability"])
    fig, ax = plt.subplots(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color=AXIS, linestyle="--", linewidth=1.5, label="Perfectly calibrated")
    ax.plot(pts[:, 0], pts[:, 1], color=BLUE, marker="o", markersize=6, label="Model (after scaling)")
    ax.axvline(conf["tau"], color=ORANGE, linewidth=1.5)
    ax.text(conf["tau"] + 0.015, 0.04, f'"not sure" below {conf["tau"]:.2f}', color=INK2, fontsize=9)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(f"{name_of(mid, True)}: ECE {conf['ece_calibrated'] * 100:.1f}%", fontsize=10.5)
    ax.legend(loc="upper left")
    save(fig, out, f"reliability_{slug(mid)}.png")


def fig_recall(groups, out, mid):
    cand = [("Centralized", get(groups, mid, "central"), INK2),
            (f"FedAvg, {SKEW_NAME[0.5]}", get(groups, mid, "fedavg", 0.5), BLUE),
            (f"FedAvg, {SKEW_NAME[0.1]}", get(groups, mid, "fedavg", 0.1), ORANGE)]
    cand = [c for c in cand if c[1]]
    if len(cand) < 2:
        return
    classes = cand[0][1][0]["classes"]
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.8 / len(cand)
    for i, (name, rs, color) in enumerate(cand):
        rec = np.mean([r["final"]["test"]["recall"] for r in rs], axis=0) * 100
        pos = np.arange(len(classes)) + (i - (len(cand) - 1) / 2) * width
        ax.bar(pos, rec, width * 0.92, color=color, label=name)
    ax.set_xticks(np.arange(len(classes)), classes)
    ax.set_ylabel("Recall on the test set (%)")
    ax.set_title(f"{name_of(mid, True)}: which expressions each setting finds")
    ax.grid(axis="x", visible=False)
    legend_below(ax, len(cand))
    save(fig, out, f"per_class_recall_{slug(mid)}.png")


def fig_site_mix(groups, out):
    picks = []
    for a in [100.0, 0.5, 0.1]:
        rs = [r for k, rs_ in groups.items() if k[1] in ("fedavg", "fedprox") and k[2] == a
              for r in rs_ if r["seed"] == 0]
        if rs:
            picks.append((a, np.array(rs[0]["site_label_mix"]) * 100, rs[0]["classes"]))
    if not picks:
        return
    fig, axes = plt.subplots(1, len(picks), figsize=(4.4 * len(picks), 3.5), squeeze=False)
    for ax, (a, mix, classes) in zip(axes[0], picks):
        ax.imshow(mix, cmap="Blues", vmin=0, vmax=max(60, mix.max()), aspect="auto")
        ax.grid(False)
        for i in range(mix.shape[0]):
            for j in range(mix.shape[1]):
                ax.text(j, i, f"{mix[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if mix[i, j] > 35 else INK)
        ax.set_xticks(range(len(classes)), classes, rotation=40, ha="right")
        ax.set_yticks(range(mix.shape[0]), [f"Site {k + 1}" for k in range(mix.shape[0])])
        ax.set_title(SKEW_NAME[a], fontsize=10)
    fig.suptitle("Emotion mix at each site, seed 0 (% of the site's images)", x=0.01, ha="left",
                 fontweight="bold")
    save(fig, out, "site_mix.png")


# --------------------------------------------------------------------------- DP-SGD
def dp_section(groups, out):
    """Privacy budget vs accuracy and leakage, only for the learning rate chosen on PublicTest."""
    if not DP_RUNS:
        return []
    choice_path = os.path.join(out, "dp_lr_choice.json")
    lr = None
    if os.path.exists(choice_path):
        with open(choice_path) as f:
            lr = json.load(f)["chosen"]
    runs = [r for r in DP_RUNS if lr is None or abs(r["lr"] - lr) < 1e-12]
    by = defaultdict(list)
    for r in runs:
        by[(model_id(r), float(r["alpha"]), float(r["dp"]["epsilon_target"]))].append(r)
    header = ["Model", "Skew", "Privacy budget ε (per site, δ=1e-5)", "Seeds", "Noise multiplier",
              "Macro-F1 (%)", "Accuracy (%)", "Worst site (%)", "MIA AUC", "TPR @ 1% FPR (%)"]
    rows, curves = [], defaultdict(list)
    for (m, a, e) in sorted(by, key=lambda k: (k[0], -k[1], -k[2])):
        rs = by[(m, a, e)]
        f = [r["final"] for r in rs]
        sig = np.mean([np.mean(r["dp"]["noise_multiplier"]) for r in rs])
        rows.append([name_of(m, True), SKEW_NAME.get(a, a), "∞ (clipping only)" if np.isinf(e)
                     else f"{e:g}", len(rs), f"{sig:.2f}", pm([x["test"]["macro_f1"] for x in f]),
                     pm([x["test"]["acc"] for x in f]), pm([x["sites"]["worst"] for x in f]),
                     pm([x["mia"]["auc"] for x in f], 1.0, 3),
                     pm([x["mia"].get("tpr_at_1pct_fpr") for x in f], 100, 2)])
        curves[(m, a)].append((e, ms([x["test"]["macro_f1"] for x in f]),
                               ms([x["mia"]["auc"] for x in f])))
    write_csv(out, "dp.csv", header, rows)
    md = ["## Differential privacy (DP-SGD at every site)", "",
          "Each site trains with DP-SGD: per-face gradients clipped, Gaussian noise added, the "
          "noise set by an RDP accountant so each site's training is (ε, δ)-DP for any one face. "
          + (f"Learning rate {lr:g}, chosen on PublicTest at ε = 3. " if lr is not None else ""),
          "", md_table(header, rows), ""]
    for (m, a), pts in curves.items():
        base = get(groups, m, "fedavg", a)
        if base:
            md += [f"Reference, non-private FedAvg for {name_of(m, True)} at {SKEW_NAME[a]}: "
                   f"macro-F1 {pm([r['final']['test']['macro_f1'] for r in base])}, MIA AUC "
                   f"{pm([r['final']['mia']['auc'] for r in base], 1.0, 3)}.", ""]
    fig_dp(curves, groups, out)
    return md


def fig_dp(curves, groups, out):
    if not curves:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for (m, a), pts in curves.items():
        pts = sorted(pts, key=lambda p: -p[0] if not np.isinf(p[0]) else -1e9)
        labels = ["∞" if np.isinf(e) else f"{e:g}" for e, _, _ in pts]
        x = np.arange(len(pts))
        for ax, idx, ylab in ((axes[0], 1, "Test macro-F1 (%)"),
                              (axes[1], 2, "Membership-inference AUC")):
            vals = [p[idx] for p in pts]
            mean = np.array([v[0] for v in vals]) * (100 if idx == 1 else 1)
            std = np.array([v[1] or 0 for v in vals]) * (100 if idx == 1 else 1)
            ax.errorbar(x, mean, yerr=std, color=BLUE, marker="o", markersize=7, capsize=3,
                        label=f"DP-SGD, {name_of(m, True)}, {SKEW_NAME[a]}")
            for xi, v in zip(x, mean):
                ax.annotate(f"{v:.1f}" if idx == 1 else f"{v:.3f}", (xi, v),
                            textcoords="offset points", xytext=(0, 9), ha="center",
                            fontsize=9, color=INK2)
            base = get(groups, m, "fedavg", a)
            if base:
                b = ms([r["final"]["test"]["macro_f1"] if idx == 1 else r["final"]["mia"]["auc"]
                        for r in base])[0] * (100 if idx == 1 else 1)
                ax.axhline(b, color=INK2, linestyle="--", linewidth=1.3,
                           label="FedAvg without DP")
            ax.set_xticks(x, labels)
            ax.set_xlabel("Privacy budget ε per site (smaller = more private)")
            ax.set_ylabel(ylab)
    axes[1].axhline(0.5, color=AXIS, linestyle=":", linewidth=1.3)
    axes[0].set_title("Accuracy paid for privacy")
    axes[1].set_title("Leakage measured by the attack")
    axes[0].legend(loc="lower right")
    save(fig, out, "dp_tradeoff.png")


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="results_v3")
    args = p.parse_args()
    for path in glob.glob(os.path.join(args.out, "mu_choice_*.json")):
        with open(path) as f:
            MU[os.path.basename(path)[10:-5]] = float(json.load(f)["chosen"])
    groups = load_runs(args.out)
    if not groups:
        return print("No runs found. Run the experiments first (python run_all.py).")
    models = study_models(groups)
    for old in glob.glob(os.path.join(args.out, "figures", "*.png")):
        os.remove(old)
    any_run = next(iter(groups.values()))[0]
    n_seeds = max(len(v) for v in groups.values())

    md = ["# Results summary", "",
          f"{any_run['data']['n_sites']} sites, {any_run['data']['n_train']:,} training images "
          f"({any_run['data']['raw_face_mb']:.0f} MB as raw faces), {len(any_run['classes'])} "
          f"classes. Mean ± std over up to {n_seeds} seed(s); each seed is a different data "
          f"split. Test numbers come from the private test split, used once per run. Centralized "
          f"and local-only training get the same number of passes over the data as FedAvg "
          f"(rounds × local epochs).", ""]

    for fname, title in (("backbone_choice.json", "Head backbone choice"),):
        path = os.path.join(args.out, fname)
        if os.path.exists(path):
            with open(path) as f:
                c = json.load(f)
            md += [f"**{title}** (PublicTest, never the test set): "
                   + ", ".join(f"{k} {v * 100:.1f}" for k, v in c["val_macro_f1"].items())
                   + f" → chosen **{c['chosen']}**.", ""]
    for path in sorted(glob.glob(os.path.join(args.out, "mu_choice_*.json"))):
        with open(path) as f:
            c = json.load(f)
        m = os.path.basename(path)[10:-5]
        md += [f"**FedProx μ for {SHORT.get(m, m)}** (PublicTest, seed 0, α=0.1): "
               + ", ".join(f"μ={float(k):g}: {v * 100:.1f}" for k, v in c["val_macro_f1"].items())
               + f" → chosen **μ={c['chosen']:g}**.", ""]

    header, rows = headline_rows(groups, models)
    write_csv(args.out, "headline.csv", header, rows)
    md += ["## Headline: the three models side by side", "", md_table(header, rows), ""]

    md += ["## Hypotheses", ""] + [f"- {h}" for h in hypotheses(groups, models)] + [""]

    all_acc, all_fair, all_priv, rec_rows = [], [], [], []
    for mid in models + [m for m in sorted({k[0] for k in groups}) if m not in models]:
        a, fr, pr = model_tables(groups, mid)
        any_m = next(r for k, rs in groups.items() if k[0] == mid for r in rs)
        md += [f"## {name_of(mid)}", "",
               f"{any_m['n_params']:,} trainable values; "
               + (f"{any_m['model_mb'] * 1000:.0f} KB" if any_m['model_mb'] < 1 else
                  fmt_mb(any_m['model_mb'])) + " travel per site per round in fp32.", "",
               "**Accuracy and communication**", "", md_table(T_ACC, a), "",
               "**Fairness across sites** (accuracy on each site's own emotion mix; personalized "
               "= each site fine-tunes the final layer on its own data)", "",
               md_table(T_FAIR, fr), "",
               "**Privacy and confidence**", "", md_table(T_PRIV, pr), ""]
        all_acc += [[name_of(mid, True)] + r for r in a]
        all_fair += [[name_of(mid, True)] + r for r in fr]
        all_priv += [[name_of(mid, True)] + r for r in pr]
        for key in sorted([k for k in groups if k[0] == mid], key=sort_key):
            rec = np.mean([r["final"]["test"]["recall"] for r in groups[key]], axis=0)
            rec_rows.append([name_of(mid, True), label_of(key)] + [f"{v * 100:.1f}" for v in rec])
        (cw, _), (cg, _) = central_on_mix(groups, mid, 0.1)
        if cw is not None:
            md += [f"Reference: the centralized model judged on the α=0.1 sites' emotion mixes has "
                   f"worst site {cw * 100:.1f}% and gap {cg * 100:.1f} pts, so anything worse than "
                   f"that under FedAvg is caused by federation, not by the mix itself.", ""]
    write_csv(args.out, "accuracy_communication.csv", ["Model"] + T_ACC, all_acc)
    write_csv(args.out, "fairness.csv", ["Model"] + T_FAIR, all_fair)
    write_csv(args.out, "privacy_confidence.csv", ["Model"] + T_PRIV, all_priv)
    classes = any_run["classes"]
    write_csv(args.out, "per_class_recall.csv", ["Model", "Setting"] + classes, rec_rows)
    md += ["## Per-class recall (%)", "", md_table(["Model", "Setting"] + classes, rec_rows), ""]
    md += dp_section(groups, args.out)

    for mid in models:
        fig_curves(groups, args.out, mid)
        fig_recall(groups, args.out, mid)
        rs = get(groups, mid, "fedavg", 0.5)
        if rs:
            run = sorted(rs, key=lambda r: r["seed"])[0]
            fig_confusion(run, args.out, mid)
            fig_reliability(run, args.out, mid)
    fig_skew(groups, args.out, models)
    fig_comm(groups, args.out, models)
    fig_fairness(groups, args.out, models)
    fig_privacy(groups, args.out, models)
    fig_site_mix(groups, args.out)
    md += ["## Figures", ""] + [f"- figures/{os.path.basename(f)}" for f in
                                sorted(glob.glob(os.path.join(args.out, "figures", "*.png")))]
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"Wrote {args.out}/summary.md, {args.out}/tables/ and {args.out}/figures/")


if __name__ == "__main__":
    main()
