import sys
from pathlib import Path

src = (Path.home() / "tmp/kss/paper_figs/collected/fig_reset/replot_fig10.py").read_text()
old = '    ax.plot([np.median(x)] * 2, [i - 0.35, i + 0.35], color="black", lw=3.5, zorder=4)\n'
assert src.count(old) == 1
# no median when exactly half of the replications never reach the criterion: it is undefined
src = src.replace(old, "    if np.isnan(e).sum() * 2 != len(e):\n    " + old)
sys.argv = ["x", sys.argv[1], sys.argv[2]]
exec(compile(src, "replot_fig10", "exec"))
