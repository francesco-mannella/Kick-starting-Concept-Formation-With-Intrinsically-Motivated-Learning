from config import SEEDS
from config import SWEEP, OUT, PIPE
import json, sys
import pandas as pd
from scipy.stats import wilcoxon

out = OUT / "fig6"
out.mkdir(parents=True, exist_ok=True)
per = pd.DataFrame([json.loads(p.read_text()) for p in sorted((SWEEP / "analysis/events_lost").glob("*.json")) if int(p.stem.split("_")[-2]) in SEEDS]).sort_values(["condition", "epoch", "seed"])
assert len(per) == 21 * len(SEEDS), len(per)
per.to_csv(out / "events_lost_per_seed.csv", index=False, float_format="%.6f")
t = pd.read_csv(SWEEP / "figures/fig567_table.csv")
t = t[~t["panel"].str.startswith("Fraction of events lost")]
assert (t.replications == len(SEEDS)).all(), "fig567_table.csv does not have all the replications"
pad = dict(figure=5, panel="Fraction of events lost", series="none", epoch=0, mean=0.0, sd=0.0, replications=0)
t = pd.concat([t, pd.DataFrame([pad | {"figure": 7}])])

d = pd.read_csv(OUT / "tables/fig_bump.csv")
g = d.groupby(["cond", "epoch"]).rho.agg(["mean", "std", "count"]).reset_index()
g["series"] = g.cond.replace({"former": "former parasite"})
assert (g["count"] == len(SEEDS)).all()
new = []
for figure, x in t[t.panel == "Internal alignment"].groupby("figure"):
    s = g[g.series.isin(x.series.unique())]
    new.append(s.rename(columns={"std": "sd", "count": "replications"}).assign(figure=figure, panel="Internal alignment")[t.columns])
t = pd.concat([t[t.panel != "Internal alignment"], *new])

per["dep"] = (per.e_own * per.lost_restricted).fillna(0)
g = per.groupby(["condition", "epoch"]).dep.agg(["mean", "std", "count"]).reset_index()
g = g.rename(columns={"condition": "series", "std": "sd", "count": "replications"})
lost = t.panel == "Fraction of events lost"
new = [g.assign(figure=f, panel="Fraction of events lost")[t.columns] for f in (5, 7)]
pd.concat([t[~lost], *new]).to_csv(out / "fig6_table.csv", index=False)
sys.argv = ["x", str(out / "fig6_table.csv"), str(out)]
exec(compile((PIPE / "plot/replot_control.py").read_text(), "replot_control", "exec"), {"__name__": "__main__"})
last = per[per.epoch == 1499].pivot(index="seed", columns="condition", values="dep")
for o in ("parasite", "former parasite"):
    diff = last.agent - last[o]
    print("agent -", o, round(diff.mean(), 3), int((diff > 0).sum()), "/", len(diff), "p", round(wilcoxon(diff).pvalue, 3))
