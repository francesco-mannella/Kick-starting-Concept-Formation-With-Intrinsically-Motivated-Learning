from config import SEEDS, LAST
from config import STUDY, SWEEP, AN, OUT
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd

R = SWEEP
EPOCHS = list(range(0, LAST, 50)) + [LAST]


def one(s):
    rng = np.random.default_rng(s)
    par = f"parasite_{s}"
    rows = []
    for cond, run, f in (("former", f"former_{s}", "trajectories.csv"), ("agent", par, "trajectories.csv"), ("parasite", par, "trajectories_par.csv")):
        for e in EPOCHS:
            t = pd.read_csv(R / run / "simulations" / run / "storage" / f"{e:06d}" / f, usecols=["episode_id", "goal_id", "touch_x", "touch_y", "proprio_x", "proprio_y"] + [f"s{i}" for i in range(40)])
            goals = [g for _, g in t.groupby(["episode_id", "goal_id"])]
            tw = [g[["touch_x", "touch_y"]].values.astype(float) for g in goals]
            pw = [g[["proprio_x", "proprio_y"]].values.astype(float) for g in goals]
            on = [g[[f"s{i}" for i in range(40)]].values.sum(1) > 0 for g in goals]
            def cross(order):
                d = []
                for i, j in enumerate(order):
                    n = min(len(tw[i]), len(pw[j]))
                    m = on[i][:n]
                    if m.any():
                        d.append(np.linalg.norm(tw[i][:n][m] - pw[j][:n][m], axis=1).mean())
                return float(np.mean(d)) if d else np.nan
            rows.append({"cond": cond, "seed": s, "epoch": e, "cross": cross(range(len(goals))), "cross_null": float(np.nanmean([cross(rng.permutation(len(goals))) for _ in range(20)]))})
    return rows


with Pool(4) as p:
    rows = sum(p.map(one, SEEDS), [])
pd.DataFrame(rows).to_csv("cross.csv", index=False)
a = pd.DataFrame(rows).groupby(["cond", "epoch"])[["cross", "cross_null"]].mean()
b = pd.read_csv("bump.csv").groupby(["cond", "epoch"])[["rho", "touch", "touch_null", "proprio", "proprio_null"]].mean()
log = pd.read_csv("log.csv").groupby(["cond", "epoch"])[["mean_lr", "mean_sigma"]].mean()
j = b.join(a).join(log)
e = [0, 50, 100, 150, 200, 250, 300, 500, 1000, LAST]
print(j[j.index.get_level_values("epoch").isin(e)].round(2).to_string())
