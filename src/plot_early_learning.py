#!/usr/bin/env python
"""Early learning of the agent and the former yoked agent: success, contact, epochs to reach success."""
import argparse
import sqlite3
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_fig567 import COLORS, GRID, INK, INK2, SURFACE, style, wide_table

SERIES = [("agent", "parasite"), ("former parasite", "former")]
PANELS = [("Success rate", "eval_episode_success_rate", (0, 1)),
          ("Fraction of steps in contact", "eval_early_contact", None)]


def epochs_to(wide, threshold, window=3):
    smooth = wide.rolling(window, min_periods=1).mean()
    return {seed: (smooth.index[smooth[seed] >= threshold][0] if (smooth[seed] >= threshold).any() else None) for seed in wide}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", required=True)
    p.add_argument("--out", default="figures")
    p.add_argument("--last", type=int, default=500)
    p.add_argument("--threshold", type=float, default=0.8)
    a = p.parse_args()
    con = sqlite3.connect(a.db)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    success = {label: wide_table(con, group, "eval_episode_success_rate") for label, group in SERIES}
    reached = {label: epochs_to(w, a.threshold) for label, w in success.items()}

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), facecolor=SURFACE)
    rows = []
    for ax, (title, key, ylim) in zip(axes, PANELS):
        style(ax)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Epoch", color=INK2, fontsize=9)
        for label, group in SERIES:
            w = wide_table(con, group, key).loc[:a.last]
            for seed in w:
                never = reached[label].get(seed) is None
                ax.plot(w.index, w[seed], color=COLORS[label], linewidth=0.7, alpha=0.35, linestyle="--" if never else "-")
            ax.plot(w.index, w.mean(axis=1), color=COLORS[label], linewidth=2, label=label,
                    marker="o" if len(w) < 20 else None, markersize=3)
            rows += [(title.replace("\n", " "), label, step, m, s, w.shape[1]) for step, m, s in zip(w.index, w.mean(axis=1), w.std(axis=1))]
        ax.set_xlim(0, a.last)
        if ylim:
            ax.set_ylim(*ylim)
        else:
            ax.set_ylim(bottom=0)

    ax = axes[2]
    style(ax)
    ax.set_title(f"Epochs to reach success {a.threshold}\n(mean of 3 evaluations)", color=INK, fontsize=11, loc="left")
    never_x = max(e for r in reached.values() for e in r.values() if e is not None) + 150
    rng = np.random.default_rng(0)
    for i, (label, _) in enumerate(SERIES):
        values = list(reached[label].values())
        x = np.array([never_x if v is None else v for v in values], float)
        y = i + rng.uniform(-0.15, 0.15, len(x))
        ax.scatter(x, y, color=COLORS[label], s=28, zorder=3)
        # a replication that never reaches the threshold counts as later than any epoch
        med = np.median([np.inf if v is None else v for v in values])
        assert np.isfinite(med), f"half or more of the {label} replications never reach the threshold"
        ax.plot([med] * 2, [i - 0.3, i + 0.3], color=INK, linewidth=1.5)
        rows += [("epochs to reach success", f"{label} {seed}", v, None, None, 1) for seed, v in reached[label].items()]
    ax.set_yticks(range(len(SERIES)), [label for label, _ in SERIES], color=INK2)
    ax.set_ylim(-0.6, len(SERIES) - 0.4)
    ax.axvline(never_x - 75, color=GRID, linewidth=1)
    ticks = [t for t in ax.get_xticks() if 0 <= t < never_x - 75]
    ax.set_xticks(ticks + [never_x], [f"{t:.0f}" for t in ticks] + ["never"])
    ax.set_xlim(-25, never_x + 60)
    ax.set_xlabel("Epoch", color=INK2, fontsize=9)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, labelcolor=INK, fontsize=10)
    fig.text(0.005, 0.01, f"Thick lines: mean over {success['agent'].shape[1]} replications; thin lines: single replications, "
             "dashed when success never reaches the threshold. Black ticks: median over replications, counting those that never reach it as later than any epoch.",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    path = out / "fig9_early_learning.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    pd.DataFrame(rows, columns=["panel", "series", "epoch", "mean", "sd", "replications"]).to_csv(out / "early_learning_table.csv", index=False)
    print(path)


if __name__ == "__main__":
    main()
