from config import STUDY, SWEEP, AN, OUT, map_side
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd

R = SWEEP
side = map_side()
grid = np.stack(np.meshgrid(np.arange(side), np.arange(side))).reshape(2, -1).T.astype(float)
G = np.exp(-0.5 * ((grid[:, None] - grid[None]) ** 2).sum(-1) / 2.0 ** 2)
W = G / G.sum(-1, keepdims=True)


def one(k):
    cond, s, e = k
    run = f"former_{s}" if cond == "former" else f"parasite_{s}"
    f = "weights-parasite.npy" if cond == "parasite" else "weights.npy"
    w = np.load(R / run / "simulations" / run / "storage" / f"{e:06d}" / f, allow_pickle=True)[0]
    return float(np.tanh(6.0 * (W @ w["predict"])).mean())


b = pd.read_csv("bump.csv")
with Pool(4) as p:
    b["rho"] = p.map(one, list(zip(b.cond, b.seed, b.epoch)))
b = b.merge(pd.read_csv("cross.csv"), on=["cond", "seed", "epoch"])
log = pd.read_csv("log.csv")
b = b.merge(log, on=["cond", "seed", "epoch"], how="left")
d = (b.rho - b.grid_comp_mean)[b.epoch >= 200]
print("CHECK", d.abs().mean(), d.abs().max(), int(d.notna().sum()))
keep = ["cond", "seed", "epoch", "rho", "grid_comp_mean", "mean_lr", "mean_sigma", "cross", "cross_null", "touch", "touch_null", "proprio", "proprio_null"]
keep += [f"{m}_{k}" for m in ("visual", "ssensory", "proprio", "policy") for k in ("from", "step", "nearest")]
b[keep].to_csv("all.csv", index=False, float_format="%.3f")
print(b[keep].to_csv(index=False, float_format="%.3f"))
