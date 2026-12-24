import sqlite3, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from config import LAST

def load(root):
    c = sqlite3.connect(f"file:{root}/runs.db?mode=ro", uri=True)
    d = pd.read_sql("select r.name, m.step, m.key, m.value from metrics m join runs r on r.id=m.run_id", c)
    d["value"] = pd.to_numeric(d.value, errors="coerce")
    d["cond"] = d.name.str[:-4]; d["seed"] = d.name.str[-3:].astype(int)
    return d

def table(d, cond, key):
    s = d[(d.cond == cond) & (d.key == key)]
    return s.drop_duplicates(["seed", "step"], keep="last").pivot(index="step", columns="seed", values="value").sort_index()

def show(tag, t, epochs):
    out = []
    for e in epochs:
        if e in t.index:
            v = t.loc[e].dropna()
            out.append(f"{e}: {v.mean():.3f} ({v.std(ddof=0):.3f}, n={len(v)})")
        else:
            out.append(f"{e}: missing")
    print(f"{tag:34s}", "; ".join(out))

root = Path(sys.argv[1]); d = load(root)
print("conditions", sorted(d.cond.unique()))
for cond in ("parasite", "former"):
    for key in [k for k in ("episode_success_rate", "episode_success_rate_par") ]:
        pass
keys = sorted(d.key.unique())
series = {"agent": ("parasite", ""), "parasite": ("parasite", "_par"), "former": ("former", "")}
for name, (cond, suf) in series.items():
    for key, ep in (("eval_episode_success_rate", [50, 200, LAST]), ("mean_cum_match", [150, 200, 500, LAST]),
                    ("eval_success_above_null", [250, LAST]), ("eval_gain_lost", [250, LAST]), ("eval_gain_same", [LAST]),
                    ("eval_gain_other", [LAST]), ("eval_gain_events", [LAST]), ("eval_success_own", [LAST])):
        k = key + suf
        if k in keys:
            t = table(d, cond, k)
            show(f"{name} {key}", t, ep)
    t = table(d, cond, "mean_cum_match" + suf)
    m = t.mean(axis=1)
    w = m[m.index >= 1]
    print(f"{name} alignment: start {m.iloc[0]:.3f}, min over epochs {w.min():.3f} at {w.idxmin()}, per-seed min {t[t.index>=1].min().min():.2f}-{t[t.index>=1].min().max():.2f}")
    g = table(d, cond, "eval_gain_lost" + suf)
    print(f"{name} lost mean epochs 250+: {g[g.index>=250].mean(axis=1).mean():.3f}")
a, p = table(d, "parasite", "eval_gain_lost"), table(d, "parasite", "eval_gain_lost_par")
e, ep = table(d, "parasite", "eval_gain_events"), table(d, "parasite", "eval_gain_events_par")
have = ep.loc[LAST] > 0
print("parasite with events", int(have.sum()), "mean events", round(ep.loc[LAST].mean(), 3), "lost lower than agent", int((p.loc[LAST][have] < a.loc[LAST][have]).sum()), "of", int(have.sum()), "lost over those", round(p.loc[LAST][have].mean(), 3))
ctr = {}
for name, cond in (("agent", "parasite"), ("former", "former")):
    s = table(d, cond, "eval_episode_success_rate"); s = s[(s.index <= 500) & (s.index % 50 == 0)]
    sm = s.rolling(3, min_periods=1).mean()
    first = sm.apply(lambda c: c[c >= 0.8].index.min())
    print(f"{name} epochs to 0.8: median {first.fillna(10**6).median():.0f}, not reached {int(first.isna().sum())}, per seed", [None if np.isnan(v) else int(v) for v in first])
    print(f"{name} success mean 0-450: {s[s.index<=450].mean().mean():.3f}")
    if "eval_early_contact" in keys:
        c = table(d, cond, "eval_early_contact"); c = c[(c.index <= 450) & (c.index % 50 == 0)]
        ctr[name] = c
        print(f"{name} contact mean 0-450: {c.mean().mean():.3f} (epochs {list(c.index)})")
