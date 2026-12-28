from config import SEEDS, LAST
from config import STUDY, SWEEP, AN, OUT, map_side
import sqlite3
import sys
from pathlib import Path
import numpy as np
import pandas as pd

R = SWEEP
OUT = OUT / "bump"
OUT.mkdir(parents=True, exist_ok=True)
EPOCHS = list(range(0, LAST, 50)) + [LAST]
MAPS = ["visual", "ssensory", "proprio", "policy"]
side = map_side()
grid = np.stack(np.meshgrid(np.arange(side), np.arange(side))).reshape(2, -1).T.astype(float)
d2 = ((grid[:, None] - grid[None]) ** 2).sum(-1)
K = np.exp(-0.5 * d2 / 2.0 ** 2)
K /= K.sum(1, keepdims=True)
rng = np.random.default_rng(0)


def cond_paths(s):
    par = f"parasite_{s}"
    return {
        "former": (f"former_{s}", "weights.npy", "trajectories.csv"),
        "agent": (par, "weights.npy", "trajectories.csv"),
        "parasite": (par, "weights-parasite.npy", "trajectories_par.csv"),
    }


def ck(run, e):
    return R / run / "simulations" / run / "storage" / f"{e:06d}"


def pdist(a, b):
    return np.sqrt(np.maximum((a ** 2).sum(0)[:, None] + (b ** 2).sum(0)[None] - 2 * a.T @ b, 0))


def alignment(path):
    t = pd.read_csv(path, usecols=["episode_id", "goal_id", "ts", "prototype_x", "prototype_y", "visual_x", "visual_y", "touch_x", "touch_y", "proprio_x", "proprio_y"])
    goals = [g for _, g in t.groupby(["episode_id", "goal_id"], sort=True)]
    nodes = np.array([g[["prototype_x", "prototype_y"]].iloc[0].values for g in goals], float)
    out = {}
    for name in ("touch", "proprio", "visual"):
        win = [g[[f"{name}_x", f"{name}_y"]].values.astype(float) for g in goals]
        if name == "visual":
            win = [w[:1] for w in win]
        best = lambda targets: np.mean([np.linalg.norm(w - n, axis=1).min() for w, n in zip(win, targets)])
        out[name] = best(nodes)
        out[name + "_null"] = np.mean([best(nodes[rng.permutation(len(nodes))]) for _ in range(50)])
    out["goals"] = len(goals)
    return out


rows = []
for s in SEEDS:
    base = np.load(ck(f"parasite_{s}", LAST) / "weights-parasite.npy", allow_pickle=True)[0]
    for cond, (run, wf, tf) in cond_paths(s).items():
        prev = None
        for e in EPOCHS:
            w = np.load(ck(run, e) / wf, allow_pickle=True)[0]
            row = {"cond": cond, "seed": s, "epoch": e, "rho": float(np.tanh(6.0 * (K @ w["predict"])).mean())}
            matched = []
            for m in MAPS:
                spread = np.sqrt(((base[m] - base[m].mean(1, keepdims=True)) ** 2).sum(0).mean())
                dist = lambda a, b: float(np.sqrt(((a - b) ** 2).sum(0)).mean() / spread)
                row[f"{m}_from"] = dist(w[m], base[m])
                if prev is not None:
                    row[f"{m}_step"] = dist(w[m], prev[m])
                d = pdist(w[m], base[m])
                row[f"{m}_nearest"] = float(d.min(1).mean() / spread)
                matched.append(grid[d.argmin(1)])
            pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
            row["comove"] = float(np.mean([np.linalg.norm(matched[i] - matched[j], axis=1).mean() for i, j in pairs]))
            row["comove_null"] = float(np.mean([np.linalg.norm(matched[i] - matched[j][rng.permutation(len(grid))], axis=1).mean() for i, j in pairs for _ in range(20)]))
            row.update(alignment(ck(run, e) / tf))
            rows.append(row)
            prev = w
    print("done", s, file=sys.stderr, flush=True)
pd.DataFrame(rows).to_csv(OUT / "bump.csv", index=False)

con = sqlite3.connect(f"file:{R}/runs.db?mode=ro", uri=True)
log = pd.read_sql("select r.name, m.step as epoch, m.key, m.value from metrics m join runs r on r.id=m.run_id where m.key in ('mean_lr','mean_sigma','grid_comp_mean')", con)
log["cond"] = np.where(log.name.str.startswith("former"), "former", "agent")
log = log[log.name.str.match("^(former|parasite)_\\d+$")]
log["seed"] = log.name.str[-3:].astype(int)
log.pivot_table(index=["cond", "seed", "epoch"], columns="key", values="value").reset_index().to_csv(OUT / "log.csv", index=False)
print(pd.DataFrame(rows).groupby(["cond", "epoch"]).mean(numeric_only=True).loc[["former", "agent"]].query(f"epoch in [0,50,100,150,200,250,300,500,{LAST}]")[["rho", "touch", "touch_null", "proprio", "proprio_null", "visual", "comove", "comove_null", "policy_nearest", "proprio_nearest", "goals"]].round(2).to_string())
