from pathlib import Path
import numpy as np, pandas as pd, __main__
from SMMain import Main, inner_faces
__main__.Main = Main
base = Path.home() / "tmp/kss/ln/gray/figs/cand/s100_317_7_1/final"
P = np.load(base / "main.dump.npy", allow_pickle=True)[0].params
L, R = inner_faces(P)
t = pd.read_csv(base / "trajectory_df.csv")
print(P.visual_gray, P.drop_first_n_steps, P.policy_selection_steps, t.columns[:12].tolist())
key = [k for k in ("e_seed",) if k in t.columns]
e = t[t.episode_id == 7]
if key: e = e[e.e_seed == 317]
print("rows", len(e))
for gid, g in e.groupby("goal_id"):
    i0 = int((e.goal_id < gid).sum())
    s = g[[f"s{i}" for i in range(40)]].values
    both = (s[:, L].sum(1) > 0) & (s[:, R].sum(1) > 0)
    node = np.round(g[["prototype_x", "prototype_y"]].iloc[0].values)
    d = lambda n: np.linalg.norm(g[[f"{n}_x", f"{n}_y"]].values - node, axis=1)
    print("goal", gid, "start", i0, "steps", len(g), "node", node, "both", int(both.sum()), "onset", int(both.argmax()) if both.any() else -1,
          "last10", int(both[-10:].sum()), "touch dist end", d("touch")[-5:].round(1), "pro end", d("proprio")[-5:].round(1),
          "match first/max/last", g.match.iloc[0].round(2), g.match.max().round(2), g.match.iloc[-1].round(2))
g = e[e.goal_id == 1]
