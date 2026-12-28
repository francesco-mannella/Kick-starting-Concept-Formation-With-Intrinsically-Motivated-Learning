from config import SEEDS, LAST
from config import OUT
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SRC = OUT / "bump/all.csv"
OUT = str(OUT / "supp") + "/"
text = open(SRC).read()
df = pd.read_csv(io.StringIO(text[text.index("cond,seed,epoch"):]))
(__import__("pathlib").Path(OUT)).mkdir(parents=True, exist_ok=True)
from config import OUT as STUDY_OUT
(STUDY_OUT / "tables").mkdir(parents=True, exist_ok=True)
df.to_csv(STUDY_OUT / "tables/fig_bump.csv", index=False)
assert len(df) == 3 * len(range(0, LAST, 50)) * len(SEEDS) + 3 * len(SEEDS)
df.to_csv(OUT + "fig_bump.csv", index=False)
df["goal"] = (df.touch + df.proprio) / 2
df["goal_null"] = (df.touch_null + df.proprio_null) / 2
MAPS = {"visual": "vision", "ssensory": "touch", "proprio": "proprioception", "policy": "policy"}
df["step_mean"] = df[[f"{m}_step" for m in MAPS]].mean(axis=1, skipna=False)
C = {"agent": "#123f7a", "parasite": "#e0621f", "former": "#35c48e"}
S = {"agent": "-", "parasite": (0, (4, 1.6)), "former": (0, (1, 1))}
NAME = {"agent": "agent", "parasite": "parasite", "former": "former parasite"}

fig, ax = plt.subplot_mosaic([["wc", "goal"], ["plast", "pred"]], figsize=(10, 7.4))


def curve(a, cond, col, label=None, color=None, ls=None, band=True):
    g = df[df.cond == cond].groupby("epoch")[col]
    m, sd = g.mean(), g.std()
    color = color or C[cond]
    hl = cond == "former"
    ref = col.endswith("_null")
    single = col.startswith(("visual_", "ssensory_", "proprio_", "policy_", "mean_"))
    ls = "-." if ref else ls if ls is not None else "-" if hl else S[cond]
    lw = 2 if single else (1.4 if ref else 3.4) if hl else (0.8 if ref else 1.1)
    a.plot(m.index, m, color=color, ls=ls, lw=lw, label=label, alpha=1 if hl else 0.5, zorder=3 if hl else 2)
    if band:
        a.fill_between(m.index, m - sd, m + sd, color=color, alpha=0.2 if hl else 0.07, lw=0, zorder=1)


wc, goal, plast, pred = (ax[k] for k in ("wc", "goal", "plast", "pred"))
for c in ("agent", "former"):
    curve(wc, c, "step_mean", NAME[c])
    curve(goal, c, "goal", NAME[c])
    curve(goal, c, "goal_null", f"{NAME[c]}, shuffled", color=C[c], band=False)
curve(plast, "former", "mean_lr", "learning rate", ls="-")
curve(plast, "former", "mean_sigma", "neighbourhood width", ls="--")
for c in ("agent", "parasite", "former"):
    curve(pred, c, "rho", NAME[c])
titles = ["a  Weight change per 50 epochs, mean of 4 maps", "b  Goal vs touch and posture position", "c  Former parasite: plasticity",
          "d  Alignment read by the predictor"]
labels = ["distance / prototype spread", "grid distance", "value", "alignment"]
for a, t, y in zip((wc, goal, plast, pred), titles, labels):
    a.set_title(t, loc="left", fontsize=12)
    a.set_xlabel("epoch")
    a.set_ylabel(y)
    a.set_xlim(0, 1500 if LAST == 1499 else LAST)
    a.set_ylim(0, None)
    a.spines[["top", "right"]].set_visible(False)
    a.legend(frameon=False, fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT + "fig_bump.png", dpi=200)

t = df.groupby(["cond", "epoch"])[["rho", "cross", "cross_null", "goal", "goal_null", "step_mean", "mean_lr", "mean_sigma"]].mean()
print(t.loc["former"].loc[[0, 50, 100, 150, 200, 250, 300, LAST]].round(2).to_string())
print(t.loc["parasite"].loc[[LAST]].round(2).to_string())
print("usable reps for cross:", df[df.epoch <= 300].groupby(["cond", "epoch"]).cross.count().loc["former"].to_dict())
print(df[df.epoch == LAST].groupby("cond")[[f"{m}_from" for m in MAPS]].mean().round(2).to_string())
