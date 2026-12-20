from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
import __main__
from SMMain import Main, inner_faces

__main__.Main = Main
R = Path.home() / "tmp/kss/ln/yoked/knorm2sigma3inv001gfbgray/analysis/demos_work"


def one(seed):
    base = R / f"seed_{seed}/parasite_{seed}/simulations/parasite_{seed}/storage/final_ckpt"
    params = np.load(base / "main.dump.npy", allow_pickle=True)[0].params
    assert params.visual_gray
    left, right = inner_faces(params)
    w = np.load(base / "weights.npy", allow_pickle=True)[0]["visual"]
    t = pd.read_csv(base / "eval/trajectory_df.csv")
    key = "e_seed"
    rows = []
    for (es, ep), e in t.groupby([key, "episode_id"]):
        goals = [g for _, g in e.groupby("goal_id")]
        for gi, g in enumerate(goals[:-1]):
            s = g[[f"s{i}" for i in range(40)]].values
            both = (s[:, left].sum(1) > 0) & (s[:, right].sum(1) > 0)
            node = np.round(g[["prototype_x", "prototype_y"]].iloc[0].values).astype(int)
            proto = w[:, node[0] * 10 + node[1]]
            dist = lambda n: np.linalg.norm(g[[f"{n}_x", f"{n}_y"]].values - node, axis=1)
            dt, dp = dist("touch"), dist("proprio")
            rows.append(dict(onset=int(np.argmax(both)) if both.any() else -1, seed=seed, e_seed=es, episode=ep, goal=int(g.goal_id.iat[0]), steps=len(g), node=f"{node[0]},{node[1]}",
                             grasp=int(both.sum()), grasp_end=int(both[-10:].sum()), touch_min=dt[-10:].min(), touch_end=dt[-5:].mean(),
                             pro_min=dp[-10:].min(), pro_end=dp[-5:].mean(), dark=float(proto.min()), ndark=int((proto < 0.5).sum()),
                             match=float(g.match.values[-10:].max()), t0=int((e.goal_id < g.goal_id.iat[0]).sum())))
    return rows


with Pool(10) as p:
    d = pd.DataFrame(sum(p.map(one, range(100, 110)), []))
d.to_csv("demo_search.csv", index=False)
d = d.drop_duplicates(["seed", "episode", "goal", "steps", "node", "grasp", "touch_end"])
q = d[d.steps.between(30, 120) & (d.onset >= 5) & (d.grasp_end >= 8) & (d.ndark >= 6)].copy()
q["score"] = q.grasp_end / 5 + q.grasp.clip(upper=30) / 15 - (q.touch_end + q.pro_end) / 2 + q.ndark.clip(upper=40) / 40
print("pass", len(q))
print(q.sort_values("score", ascending=False).groupby("seed").head(2).head(10)[["seed","e_seed","episode","goal","steps","node","onset","grasp","grasp_end","touch_end","pro_end","ndark","match","score"]].round(2).to_string(index=False))
