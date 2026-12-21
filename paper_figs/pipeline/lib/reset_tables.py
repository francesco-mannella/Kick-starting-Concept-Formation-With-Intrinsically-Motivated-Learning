from config import SEEDS
import sqlite3, sys
from pathlib import Path
import pandas as pd

KEYS = ["eval_episode_success_rate", "eval_early_contact", "eval_early_events"]
sweep_db, roots, out = sys.argv[1], sys.argv[2].split(","), Path(sys.argv[3])


def read(db, grp):
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    df = pd.read_sql("select r.name, m.step, m.key, m.value from metrics m join runs r on r.id=m.run_id where r.grp=? and m.key in (?,?,?)", c, params=[grp, *KEYS])
    df["seed"] = df["name"].str[-3:].astype(int)
    return df.drop(columns="name")


parts = [read(sweep_db, g).query("step <= 500").assign(arm=a) for a, g in (("agent", "parasite"), ("former", "former"))]
parts += [read(f"{r}/{a}/runs.db", "former").assign(arm=a) for a in ("comp", "pol", "polcomp", "sens") for r in roots]
d = pd.concat(parts)
d = d[d.seed.isin(SEEDS)]
short = d.groupby("arm").seed.nunique()
if (short < len(SEEDS)).any():
    print("WARNING: replications missing per arm", (len(SEEDS) - short[short < len(SEEDS)]).to_dict())
assert not d.duplicated(["arm", "seed", "step", "key"]).any()
curves = d.groupby(["key", "arm", "step"]).value.agg(["mean", "std", "count"]).reset_index()
curves.columns = ["key", "arm", "epoch", "mean", "sd", "seeds"]
rows = []
for (arm, seed), g in d.groupby(["arm", "seed"]):
    w = g.pivot(index="step", columns="key", values="value")
    smooth = w[KEYS[0]].dropna().rolling(3, min_periods=1).mean()
    hit = smooth.index[smooth >= 0.8]
    first = w[w.index <= 450]
    rows.append(dict(arm=arm, seed=seed, epochs_to_08=hit[0] if len(hit) else None, success=first[KEYS[0]].mean(), contact=first[KEYS[1]].mean(),
                     events=first[KEYS[2]].mean(), n_success=first[KEYS[0]].count(), n_contact=first[KEYS[1]].count()))
curves.to_csv(out / "reset_gfb_curves.csv", index=False)
pd.DataFrame(rows).to_csv(out / "reset_gfb_per_seed.csv", index=False)
