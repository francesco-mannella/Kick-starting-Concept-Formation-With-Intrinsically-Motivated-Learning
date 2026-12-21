import sys
from pathlib import Path

src = (Path(__file__).parent / "fig_emp.py").read_text()
mark = '        ticks += [(base, "agent"), (base + 1, "null")]\n'
assert src.count(mark) == 1
# H(G|C) at epoch 1499, mean over the 10 gray replications
src = src.replace(mark, '        a.plot([base - 0.5, base + 1.5], [0.787] * 2, color=INK, lw=2.0, ls=(0, (1, 1.2)), zorder=1)\n'
                  '        a.text(base + 1.5, 0.787 - 0.03, "H(G | C)", va="top", ha="right", fontsize=14, color=INK)\n' + mark)
exec(compile(src, "fig_emp", "exec"))
