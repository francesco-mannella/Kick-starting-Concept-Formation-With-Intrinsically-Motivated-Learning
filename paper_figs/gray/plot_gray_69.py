import io, json, runpy, sys
from pathlib import Path
import pandas as pd

R = Path.home() / "tmp/kss/paper_figs"
O = R / "gray/out"
text = Path(sys.argv[1]).read_text()
a, b = text.split("@@@EARLY\n")
t = pd.read_csv(io.StringIO(a))
t = t[~t["panel"].str.startswith("Fraction of events lost")]
pad = dict(figure=5, panel="Fraction of events lost", series="none", epoch=0, mean=0.0, sd=0.0, replications=0)
t = pd.concat([t, pd.DataFrame([pad | {"figure": 7}])])
t.to_csv(O / "fig6/fig567_table_noevents.csv", index=False)

src = (R / "collected/fig_control_curves/replot_fig5.py").read_text()
mark = "    fig.legend(handles.values()"
assert src.count(mark) == 1
src = src.replace(mark, '    axes[1, 1].text(0.5, 0.5, "gray replays still running", transform=axes[1, 1].transAxes, ha="center", fontsize=16, color=INK2)\n' + mark)
sys.argv = ["x", str(O / "fig6/fig567_table_noevents.csv"), str(O / "fig6")]
exec(compile(src, "replot_fig5", "exec"), {"__name__": "__main__"})

e = pd.read_csv(io.StringIO(b.strip()))
data = {}
for label in ("agent", "former parasite"):
    s = e[(e["panel"] == "epochs to reach success") & e["series"].str.fullmatch(label + r" \d+")]
    data[label] = {"reached": {r.series.split()[-1]: (None if pd.isna(r.epoch) else int(r.epoch)) for r in s.itertuples()}}
    for key, title in (("eval_episode_success_rate", "Success rate"), ("eval_early_contact", "Fraction of steps in contact")):
        w = e[(e["series"] == label) & e["panel"].str.replace("\n", " ").str.startswith(title)].astype({"epoch": int})
        data[label][key] = {"epoch": w["epoch"].tolist(), "mean": w["mean"].tolist(), "sd": w["sd"].tolist()}
    assert len(data[label]["reached"]) == 10 and data[label]["eval_early_contact"]["epoch"]
(O / "fig9/fig9_data_gray.json").write_text(json.dumps(data))
src = (R / "collected/fig_early_learning/replot_fig9.py").read_text()
old = src[src.index("        w = pd.DataFrame("):src.index("        ax.fill_between(w.index")]
src = src.replace(old, '        d = data[label][key]\n        w = pd.DataFrame({"m": d["mean"]}, index=d["epoch"])\n        m, sd = w["m"], pd.Series(d["sd"], index=d["epoch"])\n')
src = src.replace("ax.plot(w.index, w.mean(axis=1),", "ax.plot(w.index, m,")
if all(v is not None for r in data.values() for v in r["reached"].values()):
    tail = src.index("for ext in (\"png\"")
    src = src[:tail] + "ax = axes[2]\nax.lines[-1].remove()\nax.set_xticks([0, 500, 1000], ['0', '500', '1000'])\nax.set_xlim(-25, 1220)\n" + src[tail:]
sys.argv = ["x", str(O / "fig9/fig9_data_gray.json"), str(O / "fig9")]
exec(compile(src, "replot_fig9", "exec"), {"__name__": "__main__"})
