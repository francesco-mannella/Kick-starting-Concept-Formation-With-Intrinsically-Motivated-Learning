import sys
from pathlib import Path
import pandas as pd

R = Path.home() / "tmp/kss/paper_figs"
O = R / "gray/out/fig6"
d = pd.read_csv(O / "events_lost_per_seed.csv")
d["dep"] = (d.e_own * d.lost_restricted).fillna(0)
g = d.groupby(["condition", "epoch"]).dep.agg(["mean", "std", "count"]).reset_index()
assert (g["count"] == 10).all()
g = g.rename(columns={"condition": "series", "std": "sd", "count": "replications"})
t = pd.read_csv(O / "fig567_table_align.csv")
lost = t.panel == "Fraction of events lost"
new = [g.assign(figure=f, panel="Fraction of events lost")[t.columns] for f in t[lost].figure.unique()]
table = O / "dep/fig567_table_dep.csv"
pd.concat([t[~lost], *new]).to_csv(table, index=False)
src = (R / "collected/fig_control_curves/replot_fig5.py").read_text()
old = "d  Events: same vs other type"
assert src.count(old) == 1
sys.argv = ["x", str(table), str(O / "dep")]
mark = "    fig.legend(handles.values()"
assert src.count(mark) == 1
src = src.replace(mark, '    axes[1, 1].set_ylabel("fraction of all episodes", color=INK2, fontsize=14)\n' + mark)
exec(compile(src.replace(old, "d  Events lost with another movement"), "replot_fig6_dep", "exec"), {"__name__": "__main__"})
