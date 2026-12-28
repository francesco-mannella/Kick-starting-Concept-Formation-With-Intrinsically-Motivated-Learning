from config import SEEDS, SWEEP, OUT
import os
from argparse import Namespace
import numpy as np
import pandas as pd
import affordance_page as ap
import behaviour_affordance as ba
from SMMain import inner_faces
import __main__
from SMMain import Main

__main__.Main = Main
K, MIN_SHARE, W_TYPES, MIN_MATCH, MIN_GEND = 8, 0.02, 2.0, 0.8, 5
A = SWEEP / "analysis"


def policy_map(seed):
    from scipy.ndimage import label
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    base = A / f"demos_work/seed_{seed}/parasite_{seed}/simulations/parasite_{seed}/storage/final_ckpt"
    P = np.load(base / "weights.npy", allow_pickle=True)[0]["policy"].T
    y = KMeans(6, n_init=50, random_state=0).fit_predict(P)
    return dict(pol_sil=float(silhouette_score(P, y)), pol_regions=int(sum(label(y.reshape(int(round(len(y) ** 0.5)), -1) == c)[1] for c in range(6))))


def types(seed):
    d = ap.load("aff", Namespace(root=str(A / "aff_records"), out=str(A), last=150), seed)
    n = np.bincount(ba.kmeans(ba.behaviour_features(d["joints"]), K).labels_, minlength=K) / len(d["joints"])
    p = n[n > 0]
    return dict(seed=seed, type_min_share=n.min(), type_entropy=float(-(p * np.log(p)).sum() / np.log(K)), **policy_map(seed))


def segments(seed):
    base = A / f"demos_work/seed_{seed}/parasite_{seed}/simulations/parasite_{seed}/storage/final_ckpt"
    params = np.load(base / "main.dump.npy", allow_pickle=True)[0].params
    left, right = inner_faces(params)
    w = np.load(base / "weights.npy", allow_pickle=True)[0]["visual"]
    t = pd.read_csv(base / "eval/trajectory_df.csv")
    side = int(round(w.shape[1] ** 0.5))
    rows = []
    for (es, ep), e in t.groupby(["e_seed", "episode_id"]):
        goals = [g for _, g in e.groupby("goal_id")]
        for g in goals[:-1]:
            s = g[[f"s{i}" for i in range(40)]].values
            both = (s[:, left].sum(1) > 0) & (s[:, right].sum(1) > 0)
            node = np.round(g[["prototype_x", "prototype_y"]].iloc[0].values).astype(int)
            proto = w[:, node[0] * side + node[1]]
            dist = lambda n: np.linalg.norm(g[[f"{n}_x", f"{n}_y"]].values - node, axis=1) * 10 / side  # in nodes of a 10x10 map, for the score
            rows.append(dict(seed=seed, env_seed=int(es), episode=int(ep), goal=int(g.goal_id.iat[0]), steps=len(g),
                             onset=int(np.argmax(both)) if both.any() else -1, grasp=int(both.sum()), grasp_end=int(both[-10:].sum()),
                             touch_end=dist("touch")[-5:].mean(), pro_end=dist("proprio")[-5:].mean(),
                             ndark=int((proto < 0.5).sum()), match=float(g.match.values[-10:].max())))
    return rows


ty = pd.DataFrame([types(s) for s in SEEDS])
seg = pd.DataFrame(sum([segments(s) for s in SEEDS], []))
seg = seg.drop_duplicates(["seed", "episode", "goal", "steps", "grasp", "touch_end"])
ok = seg[seg.steps.between(30, 120) & (seg.onset >= 5) & (seg.grasp_end >= MIN_GEND) & (seg.ndark >= 6) & (seg.match >= MIN_MATCH)].copy()
ok = ok.merge(ty, on="seed")
ok = ok[(ok.type_min_share >= MIN_SHARE) & (ok.pol_regions <= 7)]
ok["score"] = (ok.grasp_end / 5 + ok.grasp.clip(upper=30) / 15 - (ok.touch_end + ok.pro_end) / 2 + ok.ndark.clip(upper=40) / 40
               + 2 * ok.match + W_TYPES * ok.type_entropy)
ok = ok.sort_values(["score", "pol_sil", "episode"], ascending=[False, False, True])
out = OUT / "demo_choice"
out.mkdir(parents=True, exist_ok=True)
ty.to_csv(out / "types_per_seed.csv", index=False)
seg.to_csv(out / "segments_all.csv", index=False)
ok.to_csv(out / "candidates.csv", index=False)
assert len(ok), "no segment passes the filters"
b = ok.iloc[0]
(out / "demo_choice.env").write_text(f"DEMO_SEED={int(b.seed)} DEMO_ENV_SEED={int(b.env_seed)} DEMO_EPISODE={int(b.episode)} DEMO_GOAL={int(b.goal)}\n")
cols = ["seed", "env_seed", "episode", "goal", "steps", "onset", "grasp", "grasp_end", "touch_end", "pro_end", "ndark", "match", "type_min_share", "type_entropy", "pol_sil", "pol_regions", "score"]
print(f"seeds {len(ty)}, segments {len(seg)}, pass {len(ok)}; seeds with all {K} types >= {MIN_SHARE:.0%}: {int((ty.type_min_share >= MIN_SHARE).sum())}")
print(ok[cols].head(10).round(2).to_string(index=False))
print("best per seed")
print(ok.groupby("seed").head(1)[cols].round(2).to_string(index=False))
print("chosen", (out / "demo_choice.env").read_text())
