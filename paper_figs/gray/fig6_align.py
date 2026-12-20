import sys
from pathlib import Path
import pandas as pd

R = Path.home() / "tmp/kss/paper_figs"
O = R / "gray/out"
t = pd.read_csv(O / "fig6/fig567_table_events.csv")
d = pd.read_csv(O / "supp/fig_bump.csv")
g = d.groupby(["cond", "epoch"]).rho.agg(["mean", "std", "count"]).reset_index()
g["series"] = g.cond.replace({"former": "former parasite"})
assert (g["count"] == 10).all()
old = t[t.panel == "Internal alignment"]
new = []
for figure, x in old.groupby("figure"):
    s = g[g.series.isin(x.series.unique())]
    assert set(s.series) == set(x.series)
    new.append(s.rename(columns={"std": "sd", "count": "replications"}).assign(figure=figure, panel="Internal alignment")[t.columns])
table = O / "fig6/fig567_table_align.csv"
pd.concat([t[t.panel != "Internal alignment"], *new]).to_csv(table, index=False)
sys.argv = ["x", str(table), str(O / "fig6")]
exec(compile((R / "collected/fig_control_curves/replot_fig5.py").read_text(), "replot_fig5", "exec"), {"__name__": "__main__"})
