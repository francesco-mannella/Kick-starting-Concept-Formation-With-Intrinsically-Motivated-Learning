#!/usr/bin/env python
"""Readout of the former reset pilot against the sweep's agent and former, and the figures of the report."""
import argparse
import sqlite3
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_early_learning import epochs_to
from plot_fig567 import INK, INK2, SURFACE, style, wide_table
from size_effect import parse_seeds

ARMS = {"ctrl": "no reset", "pol": "policy", "comp": "predictor", "polcomp": "policy + predictor", "sens": "sensory maps"}
COLORS = dict(zip(["agent", "ctrl", "pol", "comp", "polcomp", "sens"],
                  ["#2a78d6", "#1baf7a", "#eb6834", "#4a3aa7", "#e34948", "#eda100"]))
MEASURES = {"success": ("eval_episode_success_rate", "Success rate"),
            "contact": ("eval_early_contact", "Fraction of steps in contact"),
            "events": ("eval_early_events", "Fraction of episodes with an event"),
            "movement": ("eval_early_movement_size", "Movement size")}
GAP = ["success", "contact", "events"]
DIAG = {"policy_spread": "Policy prototype spread", "movement_size": "Movement size",
        "contact": "Fraction of steps in contact", "global_comp": "Global competence",
        "noise_sigma": "Exploration noise sigma", "ssensory_best_cos_agent": "Touch map: best-match cosine to agent"}
SETS = {"Y": ("yoked 1499", "#1baf7a"), "A": ("agent 1499", "#2a78d6"), "F": ("fresh", "#eda100")}


def load(db, group, seeds):
    con = sqlite3.connect(db)
    wide = {m: wide_table(con, group, key)[seeds] for m, (key, _) in MEASURES.items()}
    con.close()
    return wide


def pilot_figure(runs, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), facecolor=SURFACE)
    for ax, (measure, (_, title)) in zip(axes.ravel(), MEASURES.items()):
        style(ax)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Epoch", color=INK2, fontsize=9)
        for label, wide in runs.items():
            w = wide[measure].loc[:450]
            ax.plot(w.index, w.mean(axis=1), color=COLORS[label], linewidth=2, marker="o", markersize=3,
                    label=ARMS.get(label, "agent") if label != "agent" else "agent (sweep)")
        ax.set_ylim(bottom=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, labelcolor=INK, fontsize=9)
    fig.text(0.005, 0.01, "Former runs by the keys reset to a fresh initialisation; mean over 5 replications (seeds 100-104).",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def diag_figure(diag, path):
    sweeps = ["gfb", "bil4", "bil4c"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), facecolor=SURFACE)
    for ax, (measure, title) in zip(axes.ravel(), DIAG.items()):
        style(ax)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        for i, (key, (label, color)) in enumerate(SETS.items()):
            g = diag[diag.set == key].groupby("sweep")[measure]
            ax.bar(np.arange(3) + (i - 1) * 0.27, g.mean()[sweeps], 0.25, yerr=g.sem()[sweeps], color=color,
                   label=label, error_kw={"ecolor": INK2, "linewidth": 1})
        if measure == "policy_spread":
            ax.set_yscale("log")
        ax.set_xticks(range(3), sweeps)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, labelcolor=INK, fontsize=10)
    fig.text(0.005, 0.01, "Mean and standard error over 10 replications (seeds 100-109), by sweep. Fresh movement, contact "
             "and competence are measured before any learning.", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep", required=True)
    p.add_argument("--pilot", required=True)
    p.add_argument("--diag", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", default="100-104")
    a = p.parse_args()
    seeds = parse_seeds(a.seeds)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = {"agent": load(Path(a.sweep, "runs.db"), "parasite", seeds)}
    runs.update({arm: load(Path(a.pilot, arm, "runs.db"), "former", seeds) for arm in ARMS})

    former = load(Path(a.sweep, "runs.db"), "former", seeds)
    replay = max(float(np.abs(runs["ctrl"][m].loc[:450] - former[m].loc[:450]).max().max()) for m in MEASURES)

    rows = []
    for label, wide in runs.items():
        reached = epochs_to(wide["success"].loc[:500], 0.8)
        for seed in seeds:
            row = {"arm": label, "seed": seed, "epochs_to_08": reached[seed]}
            row.update({m: wide[m].loc[:450, seed].mean() for m in MEASURES})
            rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "pilot.csv", index=False)

    wide = {m: table.pivot(index="seed", columns="arm", values=m) for m in MEASURES}
    lines = ["| arm | " + " | ".join(MEASURES) + " | median epochs to success .8 (seeds reaching it) |",
             "|---" * (len(MEASURES) + 2) + "|"]
    for label in runs:
        reached = table[table.arm == label].epochs_to_08.dropna()
        cells = [f"{wide[m][label].mean():.3g}" for m in MEASURES]
        median = f"{reached.median():.0f}" if len(reached) else "-"
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {median} ({len(reached)}/{len(seeds)}) |")
    lines += ["", "Fraction of the agent-former gap closed, (arm - ctrl) / (agent - ctrl); in brackets the seeds with "
              "arm > ctrl and the paired Wilcoxon p against ctrl. Movement size is left out: the agent moves less than ctrl.", "",
              "| arm | " + " | ".join(GAP) + " |", "|---" * (len(GAP) + 1) + "|"]
    for arm in list(ARMS)[1:]:
        cells = []
        for m in GAP:
            diff = wide[m][arm] - wide[m]["ctrl"]
            gap = wide[m]["agent"].mean() - wide[m]["ctrl"].mean()
            cells.append(f"{diff.mean() / gap:.2f} ({(diff > 0).sum()}/{len(seeds)}, p {wilcoxon(diff).pvalue:.2g})")
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines += ["", "Per seed, success averaged over epochs 0-450:", "",
              wide["success"].round(2).to_csv(sep="|").strip(),
              "", f"Largest difference between ctrl and the sweep's former over epochs 0-450: {replay:g}"]
    (out / "pilot_table.md").write_text("\n".join(lines) + "\n")

    pilot_figure(runs, out / "pilot_timecourse.png")
    diag_figure(pd.read_csv(a.diag), out / "diag_bars.png")


if __name__ == "__main__":
    main()
