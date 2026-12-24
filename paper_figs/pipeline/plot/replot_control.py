import os
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAST = int(os.environ.get("LAST", 1499))
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e5e4e0"
COLORS = {"agent": "#123f7a", "parasite": "#e0621f", "former parasite": "#35c48e"}
STYLES = {"agent": ("-", "o", 0), "parasite": ((0, (4, 1.6)), "s", 100), "former parasite": ((0, (1, 1)), "^", 150)}
PANELS = [
    ("Internal alignment", "a  Internal alignment", (0, None)),
    ("Success rate", "b  Success rate", (0, 1)),
    ("Success above a null policy", "c  Success: own vs shuffled policies", None),
    ("Fraction of events lost", "d  Events lost with another movement", None),
]

table, out = Path(sys.argv[1]), Path(sys.argv[2])
df = pd.read_csv(table)
df = df[~df["panel"].str.startswith("Fraction of the gain lost")]
df["key"] = df["panel"].map(lambda p: next(k for k, _, _ in PANELS if p.startswith(k)))
df = df[df["figure"].isin(["5", "6", "7"])]
tops = (df["mean"] + df["sd"].fillna(0)).groupby(df["key"]).max()
lows = (df["mean"] - df["sd"].fillna(0)).groupby(df["key"]).min().clip(upper=0)

for number in (7,):
    sub = df[df["figure"] == str(number)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), facecolor=SURFACE)
    handles = {}
    for ax, (key, title, ylim) in zip(axes.ravel(), PANELS):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=15)
        ax.set_title(title, color=INK, fontsize=18, loc="left")
        ax.set_xlabel("Epoch", color=INK2, fontsize=16)
        for name in COLORS:
            s = sub[(sub["key"] == key) & (sub["series"] == name)].sort_values("epoch")
            if s.empty:
                continue
            color = COLORS[name]
            ax.fill_between(s["epoch"], s["mean"] - s["sd"], s["mean"] + s["sd"], color=color, alpha=0.16, linewidth=0)
            dash, marker, offset = STYLES[name]
            every = None if len(s) < 20 else [i for i, e in enumerate(s["epoch"]) if e % 250 == offset]
            (line,) = ax.plot(s["epoch"], s["mean"], color=color, linewidth=2.4, label=name, linestyle=dash,
                              marker=marker, markevery=every, markersize=7.5, markeredgecolor=SURFACE,
                              markeredgewidth=0.8, clip_on=False, zorder=3)
            handles[name] = line
        end = 1500 if LAST == 1499 else LAST
        ax.set_xlim(0, end)
        ax.set_xticks([0, 500, 1000, 1500] if end == 1500 else range(0, end + 1, 100))
        if ylim == (0, 1):
            ax.set_ylim(0, 1)
        else:
            ax.set_ylim(lows[key] * 1.02, tops[key] * 1.02)
    axes[1, 1].set_ylabel("fraction of all episodes", color=INK2, fontsize=14)
    fig.legend(handles.values(), handles.keys(), loc="upper right", ncol=len(handles),
               frameon=False, handlelength=3.5, labelcolor=INK, fontsize=17, bbox_to_anchor=(0.995, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=1.5, w_pad=2)
    name = {5: "fig5_agent.png", 6: "fig6_parasite.png", 7: "fig7_former.png"}[number]
    fig.savefig(out / name, dpi=200, facecolor=SURFACE)
    fig.savefig(out / name.replace(".png", ".svg"), facecolor=SURFACE)
    plt.close(fig)
    print(out / name)
