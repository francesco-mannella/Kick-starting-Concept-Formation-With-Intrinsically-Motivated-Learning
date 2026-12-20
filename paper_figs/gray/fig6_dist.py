import io
import sys
from pathlib import Path
import pandas as pd

R = Path.home() / "tmp/kss/paper_figs"
O = R / "gray/out/fig6/dist"
raw = Path(sys.argv[1]).read_text().replace("\x00", "")
per, bins = [pd.read_csv(io.StringIO(x.strip())) for x in raw.split("@@BINS")]
per.to_csv(O / "per_seed.csv", index=False)
bins.to_csv(O / "bins_per_seed.csv", index=False)
keep = per[per.events >= 20][["cond", "seed"]]
b = bins.merge(keep).query("n >= 10")
g = b.groupby(["cond", "bin"]).agg(d=("d", "mean"), mean=("frac", "mean"), sd=("frac", "std"), reps=("frac", "size")).reset_index()
g = g[g.reps >= 3]
x = b.groupby("bin").d.mean()
g.to_csv(O / "curve.csv", index=False)
print(g.round(3).to_string(index=False))
print(per.merge(keep).groupby("cond")[["identity", "random"]].agg(["mean", "std", "count"]).round(3).to_string())

PATCH = '''
    ax = axes[1, 1]
    ax.clear()
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=15)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.set_title("d  Replays with an event", color=INK, fontsize=18, loc="left")
    ax.set_xlabel("Distance of replay from own movement (rad)", color=INK2, fontsize=14)
    for cond, name in (("agent", "agent"), ("former", "former parasite")):
        s = CURVE[CURVE.cond == cond].sort_values("bin")
        xs = XS.loc[s["bin"]].to_numpy()
        dash, marker, _ = STYLES[name]
        ax.fill_between(xs, s["mean"] - s["sd"], s["mean"] + s["sd"], color=COLORS[name], alpha=0.16, linewidth=0)
        ax.plot(xs, s["mean"], color=COLORS[name], linewidth=2.4, linestyle=dash, marker=marker, markersize=7.5,
                markeredgecolor=SURFACE, markeredgewidth=0.8, clip_on=False, zorder=3)
    ax.set_xlim(0, None)
    ax.set_ylim(0, 1)
'''
src = (R / "collected/fig_control_curves/replot_fig5.py").read_text()
mark = "    fig.legend(handles.values()"
assert src.count(mark) == 1
src = src.replace(mark, PATCH + mark)
sys.argv = ["x", str(R / "gray/out/fig6/fig567_table_align.csv"), str(O)]
exec(compile(src, "replot_fig6_dist", "exec"), {"__name__": "__main__", "CURVE": g, "XS": x})
