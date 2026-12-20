import glob, json, os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

D = Path.home() / "tmp/kss/paper_figs/knorm2sigma3inv001gfb"
per = pd.DataFrame([json.loads(Path(f).read_text()) for f in glob.glob("ev/*.json")]).sort_values(["condition", "epoch", "seed"])
assert len(per) == 210
per.to_csv(D / "events_lost_per_seed.csv", index=False, float_format="%.6f")
table = pd.read_csv(D / "fig567_table.csv", dtype={"figure": str})
old = table[table.panel.str.startswith("Fraction of the gain lost")]
rows = []
for r in old.itertuples():
    x = per[(per.condition == r.series) & (per.epoch == r.epoch)].lost
    rows.append(dict(figure=r.figure, panel="Fraction of events lost", series=r.series, epoch=r.epoch, mean=x.mean(), sd=x.std(), replications=int(x.notna().sum())))
assert len(rows) == len(old) > 0
pd.concat([table, pd.DataFrame(rows)]).to_csv(D / "fig567_table_events.csv", index=False)
pd.set_option("display.width", 200)
for m in ("lost", "lost_restricted", "lost_episode_window", "e_own", "e_same", "e_other", "old_gain_lost"):
    for stat in ("mean", "std", "count"):
        print("==", m, stat); print(per.pivot_table(index="epoch", columns="condition", values=m, aggfunc=stat).round(3).to_string())
last = per[per.epoch == 1499]
for m in ("lost", "lost_restricted", "old_gain_lost"):
    w = last.pivot(index="seed", columns="condition", values=m)
    for other in ("parasite", "former parasite"):
        d = (w.agent - w[other]).dropna()
        print(m, "agent -", other, round(d.mean(), 3), int((d > 0).sum()), "/", len(d), "p", round(wilcoxon(d).pvalue, 3) if len(d) > 4 else None)
print("own events outside window", per.own_outside_window.sum())
print(last[last.condition == "parasite"][["seed", "e_own", "e_same", "e_other", "lost"]].to_string(index=False))
