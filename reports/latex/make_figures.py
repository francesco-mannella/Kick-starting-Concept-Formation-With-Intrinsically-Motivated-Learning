#!/usr/bin/env python
"""Builds every figure, table fragment and number macro of cti_report.tex from the saved size-effect exports.

Usage: python make_figures.py --backfill DIR_OF_CTI_JSONS [--results ~/tmp/kss/ln/size_effect] [--counterfactual CSV]
"""
import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
import size_effect as se  # noqa: E402

INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e5e4e0", "#ffffff"
SER = {"shuf": "#257de0", "within": "#f47230", "swap": "#00b894", "const": "#f2a600"}
NAME = {"shuf": "Shuffle all", "within": "Shuffle within context", "swap": "Swap", "const": "Constant mean"}
MARK = {"shuf": "o", "within": "s", "swap": "^", "const": "D"}
INTACT, UNTRAINED = "#444444", "#8a8a8a"
KEY = {"shuf": "shuffle", "within": "within", "swap": "swap", "const": "constant"}
RUNS = {"p19sig1": "Pilot, sigma 1", "p19sig3": "Pilot, sigma 3", "p19sig15": "Pilot, sigma 1.5", "p19nobil": "Pilot, no bilateral",
        "p19noprune": "Pilot, no prune", "p19nobilprune": "Pilot, no bilateral, no prune", "p19split1": "Pilot, split 5x5",
        "p19split10": "Pilot, split 10x10", "p19sig1E": "Pilot, sigma 1 + E", "s16": "Sweep 16", "s17E": "Sweep 17E", "s17PE": "Sweep 17PE", "smin": "MIN"}
EPOCH_DIAG = {"epoch": [0, 1499], "used_nodes_180": [4, 21], "chosen_nodes_36": [2, 16], "spread": [0.09871208667755127, 1.4563661813735962],
              "norm": [4.4452924728393555, 32.839080810546875], "chg_shuffle": [0.07333257212075922, 0.28432087822984126],
              "chg_const": [0.03083661603762044, 0.13078957409691067]}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})


def sem(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def save(fig, name):
    fig.savefig(HERE / "figures" / f"{name}.pdf")
    fig.savefig(HERE / "figures" / f"{name}.png", dpi=160)
    plt.close(fig)


def load_results(res):
    out = {}
    for f in sorted(Path(res, "results").glob("*_per_seed.csv")):
        d = pd.read_csv(f)
        if "mit" in d and d.mit.notna().any():
            out[f.name.replace("_per_seed.csv", "")] = d
    return out


def fig_schematic():
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)

    def box(x, y, w, h, text, fc="#f3f2ee"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=GRID, lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6, color=INK)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.3))

    box(0.0, 3.3, 2.6, 1.3, "Intact agent\n180 perturbed episodes\n(3 sizes x 3 rotations x 20)")
    box(3.1, 3.3, 2.4, 1.3, "Joint trajectories\nd1-d5, steps 51-70\n(100 numbers per episode)")
    box(6.1, 3.3, 3.7, 1.3, "Decoder of the 9 cells\nPCA 10 + linear discriminant\n5-fold CV accuracy = A_intact", fc="#e4eefb")
    box(0.0, 0.4, 2.6, 1.6, "Manipulated agent\nshuffle all / within context\nswap / constant mean\n(policies in prototypes)")
    box(3.1, 0.4, 2.4, 1.6, "Same 180 episodes\njoint trajectories\nd1-d5, steps 51-70")
    box(6.1, 0.4, 3.7, 1.6, "Fixed decoder (fitted once\non all intact episodes)\nA_cond   ->   CTI = (A_cond - 1/9)\n/ (A_intact - 1/9)", fc="#fdeee4")
    arrow(2.6, 3.95, 3.1, 3.95)
    arrow(5.5, 3.95, 6.1, 3.95)
    arrow(2.6, 1.2, 3.1, 1.2)
    arrow(5.5, 1.2, 6.1, 1.2)
    arrow(7.95, 3.3, 7.95, 2.0)
    ax.text(8.1, 2.65, "no refitting", fontsize=8, color=INK2, va="center")
    save(fig, "f1_schematic")


def fig_cti_by_condition(R):
    tags = [t for t in RUNS if t in R]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    x = np.arange(len(tags))
    for j, k in enumerate(("shuf", "within", "swap", "const")):
        m = [R[f"{t}_{k}"].cti.mean() if f"{t}_{k}" in R else np.nan for t in tags]
        e = [sem(R[f"{t}_{k}"].cti) if f"{t}_{k}" in R else np.nan for t in tags]
        ax.errorbar(x + (j - 1.5) * 0.15, m, yerr=e, fmt=MARK[k], color=SER[k], ms=5, lw=1.4, capsize=2, label=NAME[k], mec="white", mew=0.6)
    ax.axhline(1, color=INTACT, lw=1.2, ls="--")
    ax.axhline(0, color=INK2, lw=1)
    ax.text(-0.6, 1.02, "intact = 1", ha="left", va="bottom", fontsize=8, color=INTACT)
    ax.text(-0.6, -0.03, "chance = 0", ha="left", va="top", fontsize=8, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([RUNS[t] for t in tags], rotation=38, ha="right")
    ax.set_ylabel("Cell Transfer Index")
    ax.set_ylim(-0.3, 1.1)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=8)
    save(fig, "f2_cti_by_condition")


def fig_cti_vs_mit(R):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for k in ("shuf", "within", "swap", "const"):
        pts = [(R[f"{t}_{k}"].cti.mean(), R[f"{t}_{k}"].mit.mean()) for t in RUNS if f"{t}_{k}" in R]
        ax.scatter(*zip(*pts), color=SER[k], marker=MARK[k], s=34, label=NAME[k], edgecolor="white", linewidth=0.8)
    e = pd.concat([R[t] for t in R if t.endswith("_ep0")])
    ax.scatter([e.cti.mean()], [e.mit.mean()], color=UNTRAINED, marker="X", s=60, label="Untrained", edgecolor="white", linewidth=0.8)
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.2, zorder=0)
    ax.set_xlabel("Cell Transfer Index")
    ax.set_ylabel("MI transfer")
    ax.set_xlim(-0.15, 0.6)
    ax.set_ylim(-0.05, 0.8)
    ax.legend(loc="lower right", fontsize=8)
    ax.text(0.01, 0.74, "same information,\nrelabelled code", fontsize=8, color=INK2, va="top")
    save(fig, "f3_cti_vs_mit")


def fig_rejected(R):
    tags = [t for t in ("smin", "s16", "p19sig1", "p19sig3") if all(f"{t}{s}" in R for s in ("", "_shuf", "_const"))]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    w, x = 0.26, np.arange(len(tags))
    cols = {"": INTACT, "_shuf": SER["shuf"], "_const": SER["const"]}
    labs = {"": "Intact", "_shuf": "Shuffle all", "_const": "Constant mean"}
    for ax, col, scale, ylabel, title in ((axes[0], "size_total", 100, "PC1 variance explained by size (%)", "Size share of PC1 variance"),
                                           (axes[1], "cti", 1, "Cell Transfer Index", "Cell Transfer Index")):
        for j, s in enumerate(("", "_shuf", "_const")):
            m = [R[f"{t}{s}"][col].mean() * scale for t in tags]
            e = [sem(R[f"{t}{s}"][col]) * scale for t in tags]
            ax.bar(x + (j - 1) * (w + 0.02), m, w, yerr=e, color=cols[s], label=labs[s], error_kw=dict(lw=1, capsize=2, ecolor=INK2))
        ax.set_xticks(x)
        ax.set_xticklabels([RUNS[t] for t in tags], rotation=20, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=10)
    axes[1].set_ylim(-0.15, 1.3)
    axes[1].legend(fontsize=8, loc="upper right", ncol=3, columnspacing=0.8, handlelength=1.2)
    save(fig, "f4_rejected")


def load_timecourse(folder):
    rows = []
    for f in Path(folder).glob("*.json"):
        j = json.load(open(f))
        rows.append(dict(seed=int(j["run"][-3:]), epoch=j["epoch"], **j["metrics"]))
    return pd.DataFrame(rows).sort_values(["epoch", "seed"])


def band(ax, df, col, color, marker, label, ls="-"):
    g = df.groupby("epoch")[col]
    m, s = g.mean(), g.std()
    ax.fill_between(m.index, m - s, m + s, color=color, alpha=0.13, lw=0)
    ax.plot(m.index, m, color=color, lw=2, label=label, ls=ls, marker=marker, ms=3.5, markevery=3, mec="white", mew=0.5)


def fig_timecourse(T, name="f5_timecourse_cti", ref=None):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw=dict(width_ratios=[1.5, 1]))
    for k in ("shuf", "within", "swap", "const"):
        band(axes[0], T, f"cti_{KEY[k]}", SER[k], MARK[k], NAME[k])
    axes[0].axhline(0, color=INK2, lw=1)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cell Transfer Index")
    axes[0].set_ylim(-0.3, 1.1)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].set_title("Manipulated policies", loc="left", fontsize=10)
    if ref is not None:
        band(axes[1], ref, "cti_acc_ref", UNTRAINED, None, "Intact, normal eye", ls="--")
    band(axes[1], T, "cti_acc_ref", INTACT, "o", "Intact" if ref is None else "Intact, eye frozen")
    if ref is not None:
        axes[1].legend(fontsize=7.5, loc="upper right")
    axes[1].axhline(1 / 9, color=INK2, lw=1, ls="--")
    axes[1].text(1480, 1 / 9 + 0.015, "chance", ha="right", fontsize=8, color=INK2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Decoding accuracy, 9 cells")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Intact run (cross-validated)", loc="left", fontsize=10)
    save(fig, name)


def fig_timecourse_mit(T, name="f6_timecourse_mit"):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3), sharey=True)
    for ax, pre, title in ((axes[0], "cti_mit_", "9 cells"), (axes[1], "cti_mit_size_", "Size only")):
        for k in ("shuf", "within", "swap", "const"):
            band(ax, T, f"{pre}{KEY[k]}", SER[k], MARK[k], NAME[k])
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xlabel("Epoch")
        ax.set_title(title, loc="left", fontsize=10)
    axes[0].set_ylabel("MI transfer")
    axes[0].set_ylim(-0.4, 1.2)
    axes[1].legend(fontsize=8, loc="upper right")
    save(fig, name)


def fig_epoch0():
    d = EPOCH_DIAG
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 3.1), constrained_layout=True)
    lab = ["Epoch 0", "Epoch 1499"]
    axes[0].bar(lab, [s / n for s, n in zip(d["spread"], d["norm"])], 0.55, color=INTACT)
    axes[0].set_ylabel("Policy spread / policy norm")
    axes[0].set_title("Policy spread", loc="left", fontsize=9)
    w = 0.34
    axes[1].bar(np.arange(2) - w / 2 - 0.01, d["chg_shuffle"], w, color=SER["shuf"], label="Shuffle all")
    axes[1].bar(np.arange(2) + w / 2 + 0.01, d["chg_const"], w, color=SER["const"], label="Constant mean")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(lab)
    axes[1].set_ylabel("Mean trajectory change")
    axes[1].set_title("Trajectory change", loc="left", fontsize=9)
    axes[1].set_ylim(0, 0.4)
    axes[1].legend(fontsize=7.5, loc="upper left")
    w = 0.34
    axes[2].bar(np.arange(2) - w / 2 - 0.01, d["chosen_nodes_36"], w, color=INTACT, label="Chosen, 36 episodes")
    axes[2].bar(np.arange(2) + w / 2 + 0.01, d["used_nodes_180"], w, color=UNTRAINED, label="Used, 180 episodes")
    axes[2].set_xticks([0, 1])
    axes[2].set_xticklabels(lab)
    axes[2].set_ylabel("Number of nodes")
    axes[2].set_title("Nodes in use", loc="left", fontsize=9)
    axes[2].set_ylim(0, 30)
    axes[2].legend(fontsize=7.5, loc="upper left")
    save(fig, "f7_epoch0")


EYE_RUNS = {"d_int": ("Intact policy", INTACT, "-", "o"), "d_int_fz": ("Intact policy, eye frozen", INTACT, "--", "o"),
            "d_const": ("Constant mean policy", SER["const"], "-", "D"), "d_const_fz": ("Constant mean policy, eye frozen", SER["const"], "--", "D")}
EYE_BLOCKS = [(0, 5), (5, 10), (10, 15), (15, 20)]


def safe_acc(d, ctx, rot0):
    lab = se.cell_labels(ctx, rot0)
    try:
        return float((se.reference_predictions(d, ctx, rot0) == lab).mean())
    except Exception:
        return 1 / 9 if d.std(0).max() < 1e-9 else np.nan


def eye_freeze(folder):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    rows = []
    for f in sorted(Path(folder).glob("parasite_*_*.npz")):
        z = np.load(f)
        seed, epoch = (int(v) for v in re.search(r"parasite_(\d+)_(\d+)", f.name).groups())
        ctx, rot0 = z["ctx"], z["rot0"]
        lab = se.cell_labels(ctx, rot0)
        cv = lambda x, y: cross_val_score(LinearDiscriminantAnalysis(), x, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()
        row = dict(seed=seed, epoch=epoch, eye_cell=cv(z["eye"][:, [0, 5, 10, 15, 20]].reshape(len(lab), -1), lab), eye_size=cv(z["eye"][:, 0], lab // 3))
        for k in EYE_RUNS:
            row[k] = safe_acc(z[k], ctx, rot0)
            row[f"{k}_sd"] = float(z[k].std(0).mean())
            for b, (i, j) in enumerate(EYE_BLOCKS):
                row[f"{k}_b{b}"] = safe_acc(z[k][:, i:j], ctx, rot0)
        rows.append(row)
    return pd.DataFrame(rows)


def fig_eye_freeze(E, folder):
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.1), gridspec_kw=dict(width_ratios=[1, 1.15, 1.15]), constrained_layout=True)
    z = np.load(Path(folder) / "parasite_100_001499.npz")
    ax = axes[0]
    jit = np.random.default_rng(0).uniform(-0.3, 0.3, (len(z["ctx"]), 2))
    for c, col, nm in ((1, "#9cc7f2", "Small"), (2, "#257de0", "Medium"), (3, "#0d3f7a", "Large")):
        m = z["ctx"] == c
        ax.scatter(z["eye"][m, 0, 1] + jit[m, 0], z["eye"][m, 0, 0] + jit[m, 1], s=12, alpha=0.8, color=col, label=nm, edgecolor="white", linewidth=0.4)
    ax.set_xlabel("Eye position, x")
    ax.set_ylabel("Eye position, y")
    ax.set_title("Gaze at step 50 (seed 100)", loc="left", fontsize=9)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.18 * (hi - lo))
    ax.legend(fontsize=7.5, loc="upper center", ncol=3, handletextpad=0.1, columnspacing=0.8)
    x = np.arange(len(EYE_BLOCKS))
    for ax, ep, title in ((axes[1], 0, "Epoch 0 (untrained)"), (axes[2], 1499, "Epoch 1499 (trained)")):
        sub = E[E.epoch == ep]
        for k, (nm, col, ls, mk) in EYE_RUNS.items():
            m = [sub[f"{k}_b{b}"].mean() for b in range(len(EYE_BLOCKS))]
            e = [sem(sub[f"{k}_b{b}"]) for b in range(len(EYE_BLOCKS))]
            ax.errorbar(x, m, yerr=e, color=col, ls=ls, lw=2, marker=mk, ms=6, mfc=col if ls == "-" else SURFACE, mec=col, mew=1.5, capsize=2, label=nm)
        ax.axhline(1 / 9, color=INK2, lw=1, ls=":")
        ax.text(x[-1] + 0.15, 1 / 9 + 0.015, "chance", ha="right", fontsize=7.5, color=INK2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{51 + i}-{50 + j}" for i, j in EYE_BLOCKS])
        ax.set_xlabel("Steps (policy chosen at step 50)")
        ax.set_ylim(0, 1)
        ax.set_title(title, loc="left", fontsize=9)
    axes[1].set_ylabel("Decoding accuracy, 9 cells (CV)")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.62, 1.12), ncol=2, fontsize=7.5)
    save(fig, "f11_eye_freeze")


def per_class(res, tags):
    rows, conf_all, recs = [], np.zeros((9, 9)), []
    rng = np.random.default_rng(0)
    for t in tags:
        for f in se.tag_files(res, t):
            z = np.load(f)
            lab = se.cell_labels(z["ctx"], z["rot0"])
            pred = se.reference_predictions(z["d"], z["ctx"], z["rot0"])
            rec, conf = se.per_cell_recall(lab, pred)
            conf_all += conf / conf.sum(1, keepdims=True)
            p_cells = [stats.binomtest(int(round(r * 20)), 20, 1 / 9, alternative="greater").pvalue for r in rec]
            cl9 = se.cluster_agreement(z["d"], lab, 9, rng, 100)
            cl3s = se.cluster_agreement(z["d"], lab // 3, 3, rng, 100)
            cl3r = se.cluster_agreement(z["d"], lab % 3, 3, rng, 100)
            rows.append(dict(tag=t, seed=int(re.search(r"_(\d+)\.npz", f.name).group(1)), min_recall=rec.min(), mean_recall=rec.mean(),
                             cells_above=int(sum(p < 0.05 for p in p_cells)), **{f"r{i}": rec[i] for i in range(9)},
                             ari9=cl9["ari"], p9=cl9["p_ari"], ami9=cl9["ami"], ari3s=cl3s["ari"], p3s=cl3s["p_ari"], ami3s=cl3s["ami"],
                             ari3r=cl3r["ari"], p3r=cl3r["p_ari"], ami3r=cl3r["ami"]))
            recs.append(rec)
    return pd.DataFrame(rows), conf_all / len(rows)


CELLS = [f"{s}{r}" for s in "SML" for r in ("0", "22", "45")]


def fig_per_class(P, conf, tags_min=("smin",)):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    rotcol = ["#257de0", "#f47230", "#00b894"]
    for ri, rl in enumerate(("0 deg", "22.5 deg", "45 deg")):
        vals = [P[[f"r{3 * s + ri}"]].mean().iloc[0] for s in range(3)]
        errs = [sem(P[f"r{3 * s + ri}"]) for s in range(3)]
        ax.bar(np.arange(3) + (ri - 1) * 0.27, vals, 0.25, yerr=errs, color=rotcol[ri], label=f"Rotation {rl}", error_kw=dict(lw=1, capsize=2, ecolor=INK2))
    ax.axhline(1 / 9, color=INK2, lw=1, ls="--", label="Chance")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Small", "Medium", "Large"])
    ax.set_ylabel("Recall of the cell (intact, CV)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.14), columnspacing=0.8, handlelength=1.4)
    im = axes[1].imshow(conf, cmap="Blues", vmin=0, vmax=1)
    axes[1].set_xticks(range(9))
    axes[1].set_xticklabels(CELLS, rotation=90, fontsize=7)
    axes[1].set_yticks(range(9))
    axes[1].set_yticklabels(CELLS, fontsize=7)
    axes[1].set_xlabel("Predicted cell")
    axes[1].set_ylabel("True cell")
    axes[1].grid(False)
    for s in ("top", "right", "left", "bottom"):
        axes[1].spines[s].set_visible(False)
    cb = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.03)
    cb.set_label("Fraction of the cell's episodes", fontsize=8)
    save(fig, "f8_per_class")


def fig_clustering(P):
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    rng = np.random.default_rng(1)
    spec = [("ari9", "9 cells\n(k = 9)", "#257de0"), ("ari3s", "Size\n(k = 3)", "#f47230"), ("ari3r", "Rotation\n(k = 3)", "#00b894")]
    for i, (col, lab, c) in enumerate(spec):
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(P)), P[col], s=14, color=c, alpha=0.6, edgecolor="none")
        ax.plot([i - 0.3, i + 0.3], [P[col].mean()] * 2, color=INK, lw=2)
    ax.axhline(0, color=INK2, lw=1)
    ax.text(2.45, 0.015, "permutation null ~ 0", ha="right", fontsize=8, color=INK2)
    ax.set_xticks(range(3))
    ax.set_xticklabels([s[1] for s in spec])
    ax.set_ylabel("Adjusted Rand index\n(unsupervised clusters vs labels)")
    save(fig, "f9_clustering")


def fig_seed107(res, R):
    d = R["smin"].copy()
    d["touch"] = [np.nanmean(np.load(Path(res, "data", f"smin_{s}.npz"))["ft_touched"]) for s in d.seed]
    success = {100: 1.0, 101: 1.0, 102: 1.0, 103: 1.0, 104: 1.0, 105: 0.944, 106: 1.0, 107: 0.167, 108: 1.0, 109: 1.0}
    d["success"] = d.seed.map(success)
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    ax.scatter(d.touch, d.acc_ref, s=36, color=[("#f47230" if s == 107 else "#257de0") for s in d.seed], edgecolor="white", linewidth=0.8)
    for _, r in d.iterrows():
        ax.annotate(f"{int(r.seed)}", (r.touch, r.acc_ref), textcoords="offset points", xytext=(5, 3), fontsize=7.5, color=INK2)
    ax.axhline(1 / 9, color=INK2, lw=1, ls="--")
    ax.set_xlabel("Share of episodes with a touch")
    ax.set_ylabel("Intact decoding accuracy")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, 1.05)
    save(fig, "f10_seed107")
    return d


def robustness(res):
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    from sklearn.neighbors import NearestCentroid
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    decs = {"PCA 10 + LDA (default)": lambda: make_pipeline(PCA(10), LDA()), "PCA 5 + LDA": lambda: make_pipeline(PCA(5), LDA()),
            "PCA 20 + LDA": lambda: make_pipeline(PCA(20), LDA()), "Standardise + PCA 10 + nearest centroid": lambda: make_pipeline(StandardScaler(), PCA(10), NearestCentroid())}
    wins = {"steps 51-70": slice(0, 20), "steps 51-60": slice(0, 10), "steps 61-70": slice(10, 20)}
    orig, rows = se.decoder, []
    try:
        for dn, dec in decs.items():
            se.decoder = dec
            for wn, w in wins.items():
                row = {"decoder": dn, "window": wn}
                for base in ("smin", "s16"):
                    for c in ("shuf", "const"):
                        v = []
                        for s in range(100, 110):
                            r, cnd = np.load(Path(res, "data", f"{base}_{s}.npz")), np.load(Path(res, "data", f"{base}_{c}_{s}.npz"))
                            v.append(se.cell_transfer(r["d"][:, w], r["ctx"], r["rot0"], cnd["d"][:, w], n_perm=0)["cti"])
                        row[f"{base}_{c}"] = np.mean(v)
                rows.append(row)
    finally:
        se.decoder = orig
    return pd.DataFrame(rows)


def tex_table(path, header, rows, align):
    lines = ["\\begin{tabular}{" + align + "}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    Path(path).write_text("\n".join(lines) + "\n")


def f2(x):
    return "--" if pd.isna(x) else f"{x:.2f}"


def tables_and_numbers(R, T, P, seed_df, rob, cf_path, E, TF, conf):
    tabs = HERE / "tables"
    num = {}
    tags = [t for t in RUNS if t in R]
    rows1 = [[RUNS[t], str(len(R[t])), f2(R[t].acc_ref.mean()), f2(R[t].mi_ref.mean())] + [f2(R[f"{t}_{k}"].cti.mean()) if f"{t}_{k}" in R else "--" for k in ("shuf", "within", "swap", "const")] for t in tags]
    tex_table(tabs / "t1_cti.tex", ["Run", "Seeds", "Intact acc.", "Intact MI (bits)", "Shuffle all", "Within", "Swap", "Constant"], rows1, "lrrrrrrr")
    rows2 = [[RUNS[t]] + [f2(R[f"{t}_{k}"].mit.mean()) if f"{t}_{k}" in R else "--" for k in ("shuf", "within", "swap", "const")] +
             [f2(R[f"{t}_{k}"].mit_size.mean()) if f"{t}_{k}" in R else "--" for k in ("shuf", "within", "swap", "const")] for t in tags]
    tex_table(tabs / "t2_mit.tex", ["Run", "Shuffle all", "Within", "Swap", "Constant", "Shuffle all", "Within", "Swap", "Constant"], rows2, "lrrrrrrrr")
    pooled = []
    for k in ("shuf", "within", "swap", "const", "ep0"):
        d = pd.concat([R[t] for t in R if t.endswith(f"_{k}")])
        nm = "Untrained" if k == "ep0" else NAME[k]
        pooled.append([nm, str(len(d))] + [f"{d[c].mean():.2f} ({sem(d[c]):.2f})" for c in ("cti", "size_ret", "rot_ret", "mit", "mit_size")])
        for c, short in (("cti", "Cti"), ("mit", "Mit"), ("size_ret", "SizeRet"), ("rot_ret", "RotRet"), ("mit_size", "MitSize")):
            num[f"{short}{k.capitalize()}"] = f"{d[c].mean():.2f}"
        num[f"CtiSem{k.capitalize()}"] = f"{sem(d.cti):.3f}"
        num[f"N{k.capitalize()}"] = str(len(d))
    tex_table(tabs / "t3_pooled.tex", ["Manipulation", "Seeds", "CTI", "Size kept", "Rotation kept", "MI transfer", "MI transfer, size"], pooled, "lrrrrrr")
    intact = pd.concat([R[t] for t in tags])
    num["IntactAccMin"], num["IntactAccMax"] = f"{min(R[t].acc_ref.mean() for t in tags):.2f}", f"{max(R[t].acc_ref.mean() for t in tags):.2f}"
    num["IntactAccMean"], num["NIntact"] = f"{intact.acc_ref.mean():.2f}", str(len(intact))
    num["IntactMiMean"] = f"{intact.mi_ref.mean():.2f}"
    num["MinAcc"], num["MinMi"] = f"{R['smin'].acc_ref.mean():.2f}", f"{R['smin'].mi_ref.mean():.2f}"
    rows4 = []
    for t in ("smin", "s16", "p19sig1", "p19sig3"):
        for s, lab in (("", "Intact"), ("_shuf", "Shuffle all"), ("_const", "Constant mean")):
            d = R[t + s]
            rows4.append([RUNS[t] if s == "" else "", lab, f"{d.size_total.mean() * 100:.1f} ({sem(d.size_total) * 100:.1f})", f"{d.excess.mean() * 100:+.1f}", str(int((d.p_size < .05).sum())) + f"/{len(d)}",
                          f"{np.mean([abs(np.array(json.loads(a)) @ np.array(json.loads(b))) for i, a in enumerate(d.loading) for b in list(d.loading)[i + 1:]]):.2f}", f2(d.cti.mean())])
    tex_table(tabs / "t4_rejected.tex", ["Run", "Condition", "Size share of PC1 (\\%)", "Excess (\\%)", "Seeds $p<.05$", "Axis cosine", "CTI"], rows4, "llrrrrr")
    for t, key in (("smin", "Min"), ("s16", "S16")):
        for s, nm in (("", "Intact"), ("_shuf", "Shuf"), ("_const", "Const")):
            num[f"PcShare{key}{nm}"] = f"{R[t + s].size_total.mean() * 100:.1f}"
    cf = pd.read_csv(cf_path).groupby("cond")[["success", "touch", "hit2"]].mean()
    order = ["intact", "shuffle_all_used", "shuffle_within_context", "swap", "constant_mean"]
    nm = {"intact": "Intact", "shuffle_all_used": "Shuffle all", "shuffle_within_context": "Within", "swap": "Swap", "constant_mean": "Constant mean"}
    tex_table(tabs / "t5_success.tex", ["Condition", "Success rate", "Touch share", "Hit rate"], [[nm[c]] + [f"{cf.loc[c, m]:.2f}" for m in ("success", "touch", "hit2")] for c in order], "lrrr")
    num["SuccIntact"], num["SuccShuf"] = f"{cf.loc['intact', 'success']:.2f}", f"{cf.loc['shuffle_all_used', 'success']:.2f}"
    tex_table(tabs / "t6_robust.tex", ["Decoder", "Window", "MIN shuffle", "MIN const.", "S16 shuffle", "S16 const."],
              [[r.decoder, r.window] + [f2(r[c]) for c in ("smin_shuf", "smin_const", "s16_shuf", "s16_const")] for _, r in rob.iterrows()], "llrrrr")
    num["RobMax"] = f"{max(abs(rob[c] - rob[c].iloc[0]).max() for c in ('smin_shuf', 'smin_const', 's16_shuf', 's16_const')):.2f}"
    pc = [["All intact runs", str(len(P)), f"{P.mean_recall.mean():.2f}", f"{P.min_recall.mean():.2f}", f"{P.cells_above.mean():.1f}",
           f"{P.ari9.mean():.2f} ({(P.p9 < .05).mean() * 100:.0f}\\%)", f"{P.ari3s.mean():.2f} ({(P.p3s < .05).mean() * 100:.0f}\\%)", f"{P.ari3r.mean():.2f} ({(P.p3r < .05).mean() * 100:.0f}\\%)"]]
    m = P[P.tag == "smin"]
    pc.append(["MIN", str(len(m)), f"{m.mean_recall.mean():.2f}", f"{m.min_recall.mean():.2f}", f"{m.cells_above.mean():.1f}",
               f"{m.ari9.mean():.2f} ({(m.p9 < .05).mean() * 100:.0f}\\%)", f"{m.ari3s.mean():.2f} ({(m.p3s < .05).mean() * 100:.0f}\\%)", f"{m.ari3r.mean():.2f} ({(m.p3r < .05).mean() * 100:.0f}\\%)"])
    tex_table(tabs / "t7_perclass.tex", ["Runs", "Seeds", "Mean recall", "Min. recall", "Cells above chance (of 9)", "ARI, 9 cells", "ARI, size", "ARI, rotation"], pc, "lrrrrrrr")
    num["PerClassMean"], num["PerClassMin"], num["PerClassAbove"] = f"{P.mean_recall.mean():.2f}", f"{P.min_recall.mean():.2f}", f"{P.cells_above.mean():.1f}"
    num["AriNine"], num["AriSize"], num["AriRot"] = f"{P.ari9.mean():.2f}", f"{P.ari3s.mean():.2f}", f"{P.ari3r.mean():.2f}"
    num["PNine"], num["PSize"], num["PRot"] = (f"{(P[c] < .05).mean() * 100:.0f}" for c in ("p9", "p3s", "p3r"))
    num["PerClassMinLow"], num["PerClassMinHigh"] = f"{P.min_recall.min():.2f}", f"{P.min_recall.max():.2f}"
    for n, key in ((9, "Nine"), (8, "Eight"), (7, "Seven")):
        num[f"RunsCellsAbove{key}"] = str(int((P.cells_above == n).sum()))
    rec = np.diag(conf).reshape(3, 3)
    num["RecSmall"], num["RecMedium"], num["RecLarge"] = (f"{v:.2f}" for v in rec.mean(1))
    num["RecRotA"], num["RecRotB"], num["RecRotC"] = (f"{v:.2f}" for v in rec.mean(0))
    i = np.arange(9)
    same_size, same_rot, off = i[:, None] // 3 == i // 3, i[:, None] % 3 == i % 3, ~np.eye(9, dtype=bool)
    num["ErrSameSize"], num["ErrSameRot"], num["ErrBoth"] = (f"{conf[m & off].sum() / conf[off].sum() * 100:.0f}" for m in (same_size, same_rot, ~same_size & ~same_rot))
    for c, key in (("ari9", "Nine"), ("ari3s", "Size"), ("ari3r", "Rot")):
        num[f"Ari{key}Low"], num[f"Ari{key}High"] = f"{round(P[c].min(), 2) + 0:.2f}", f"{P[c].max():.2f}"
    num["AmiNine"], num["AmiSize"], num["AmiRot"] = (f"{P[c].mean():.2f}" for c in ("ami9", "ami3s", "ami3r"))
    num["RunsRotNs"] = str(int((P.p3r >= .05).sum()))
    late = T[T.epoch >= 50]
    for k in ("shuffle", "within", "swap", "constant"):
        num[f"TcCti{k.capitalize()}"] = f"{late[f'cti_{k}'].mean():.2f}"
        num[f"TcMit{k.capitalize()}"] = f"{late[f'cti_mit_{k}'].mean():.2f}"
        num[f"TcCtiZero{k.capitalize()}"] = f"{T[T.epoch == 0][f'cti_{k}'].mean():.2f}"
    num["TcAccZero"], num["TcAccLate"] = f"{T[T.epoch == 0].cti_acc_ref.mean():.2f}", f"{late.cti_acc_ref.mean():.2f}"
    lf = TF[TF.epoch >= 50]
    for k in ("shuffle", "within", "swap", "constant"):
        num[f"FzCti{k.capitalize()}"] = f"{lf[f'cti_{k}'].mean():.2f}"
        num[f"FzMit{k.capitalize()}"] = f"{lf[f'cti_mit_{k}'].mean():.2f}"
        num[f"FzCtiZero{k.capitalize()}"] = f"{TF[TF.epoch == 0][f'cti_{k}'].mean():.2f}"
    num["FzAccZero"], num["FzAccLate"] = f"{TF[TF.epoch == 0].cti_acc_ref.mean():.2f}", f"{lf.cti_acc_ref.mean():.2f}"
    num["FzEpochs"] = str(TF.epoch.nunique())
    num["TcAccMin"], num["TcAccMax"] = f"{T.groupby('epoch').cti_acc_ref.mean().min():.2f}", f"{T.groupby('epoch').cti_acc_ref.mean().max():.2f}"
    num["TcEpochs"], num["TcSeeds"] = str(T.epoch.nunique()), str(T.seed.nunique())
    num["Rho107"] = f"{stats.spearmanr(seed_df.acc_ref, seed_df.touch)[0]:.2f}"
    num["Acc107"] = f"{seed_df[seed_df.seed == 107].acc_ref.iloc[0]:.2f}"
    num["AccOthersMin"], num["AccOthersMax"] = f"{seed_df[seed_df.seed != 107].acc_ref.min():.2f}", f"{seed_df[seed_df.seed != 107].acc_ref.max():.2f}"
    for ep, nm in ((0, "Zero"), (1499, "Late")):
        sub = E[E.epoch == ep]
        for k, key in (("d_int", "Intact"), ("d_int_fz", "Frozen"), ("d_const", "Const"), ("d_const_fz", "ConstFrozen")):
            num[f"Eye{key}{nm}"] = f"{sub[k].mean():.2f}"
            num[f"Eye{key}Sd{nm}"] = f"{sub[k + '_sd'].mean():.3f}"
            num[f"Eye{key}First{nm}"] = f"{sub[k + '_b0'].mean():.2f}"
    num["EyeDecodeCell"], num["EyeDecodeSize"] = f"{E.eye_cell.mean():.2f}", f"{E.eye_size.mean():.2f}"
    num["EyeSeeds"] = str(E.seed.nunique())
    num["SpreadRatioZero"] = f"{EPOCH_DIAG['spread'][0] / EPOCH_DIAG['norm'][0]:.3f}"
    num["SpreadRatioLate"] = f"{EPOCH_DIAG['spread'][1] / EPOCH_DIAG['norm'][1]:.3f}"
    spell = str.maketrans({"0": "Zero", "1": "One", "5": "Five", "6": "Six", "7": "Seven"})
    macros = [f"\\newcommand{{\\num{k.translate(spell)}}}{{{v}}}" for k, v in sorted(num.items())]
    (HERE / "numbers.tex").write_text("\n".join(macros) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", required=True)
    ap.add_argument("--results", default=str(Path.home() / "tmp/kss/ln/size_effect"))
    ap.add_argument("--counterfactual", required=True)
    ap.add_argument("--eyefreeze", default=str(Path.home() / "tmp/kss/ln/eye_freeze"))
    ap.add_argument("--backfill-eyefz", default=str(Path.home() / "tmp/kss/ln/cti_backfill_eyefz"))
    a = ap.parse_args()
    (HERE / "figures").mkdir(exist_ok=True)
    (HERE / "tables").mkdir(exist_ok=True)
    R = load_results(a.results)
    T = load_timecourse(a.backfill)
    fig_schematic()
    fig_cti_by_condition(R)
    fig_cti_vs_mit(R)
    fig_rejected(R)
    fig_timecourse(T)
    fig_timecourse_mit(T)
    TF = load_timecourse(a.backfill_eyefz)
    fig_timecourse(TF, "f12_timecourse_cti_eyefz", ref=T)
    fig_timecourse_mit(TF, "f13_timecourse_mit_eyefz")
    fig_epoch0()
    seed_df = fig_seed107(a.results, R)
    P, conf = per_class(a.results, [t for t in RUNS if t in R])
    fig_per_class(P, conf)
    fig_clustering(P)
    P.to_csv(HERE / "tables" / "per_class_per_seed.csv", index=False)
    rob = robustness(a.results)
    E = eye_freeze(a.eyefreeze)
    fig_eye_freeze(E, a.eyefreeze)
    E.to_csv(HERE / "tables" / "eye_freeze_per_seed.csv", index=False)
    tables_and_numbers(R, T, P, seed_df, rob, a.counterfactual, E, TF, conf)
    print("done")


if __name__ == "__main__":
    main()
