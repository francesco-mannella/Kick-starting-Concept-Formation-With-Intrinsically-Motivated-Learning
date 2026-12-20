import io, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

R = Path.home() / "tmp/kss/paper_figs"
O = R / "gray/out"
rows = [json.loads(l.split(" ", 1)[1].strip("\x00 ")) for l in Path(sys.argv[1]).read_text().splitlines() if l.startswith("@")]
per = pd.DataFrame(rows).sort_values(["condition", "epoch", "seed"])
assert len(per) == 210, len(per)
per.to_csv(O / "fig6/events_lost_per_seed.csv", index=False, float_format="%.6f")
t = pd.read_csv(O / "fig6/fig567_table_noevents.csv")
t = t[~t["panel"].str.startswith("Fraction of events lost")]
ev = []
for (cond, epoch), g in per.groupby(["condition", "epoch"]):
    ev.append(dict(figure=7, panel="Fraction of events lost", series=cond, epoch=epoch, mean=g.lost_restricted.mean(), sd=g.lost_restricted.std(), replications=int(g.lost_restricted.notna().sum())))
t = pd.concat([t, pd.DataFrame(ev), pd.DataFrame(ev).assign(figure=5)])
t.to_csv(O / "fig6/fig567_table_events.csv", index=False)
sys.argv = ["x", str(O / "fig6/fig567_table_events.csv"), str(O / "fig6")]
exec(compile((R / "collected/fig_control_curves/replot_fig5.py").read_text(), "replot_fig5", "exec"), {"__name__": "__main__"})
for m in ("lost_restricted", "e_same_restricted", "e_other_restricted", "e_own"):
    for s in ("mean", "std", "count"):
        print("==", m, s); print(per.pivot_table(index="epoch", columns="condition", values=m, aggfunc=s).round(3).to_string())
last = per[per.epoch == 1499]
w = last.pivot(index="seed", columns="condition", values="lost_restricted")
for o in ("parasite", "former parasite"):
    d = (w.agent - w[o]).dropna()
    print("agent -", o, round(d.mean(), 3), int((d > 0).sum()), "/", len(d), round(wilcoxon(d).pvalue, 3))
print("parasite seeds with no event", int((last[last.condition == "parasite"].e_own == 0).sum()))
