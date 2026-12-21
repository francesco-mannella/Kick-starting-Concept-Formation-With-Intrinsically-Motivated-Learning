import sys
from pathlib import Path

R = Path.home() / "tmp/kss/paper_figs"
src_dir, out, sweep = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
src = (R / "collected/fig_type_entropy/fig7_two_c.py").read_text()


def sub(old, new):
    global src
    assert src.count(old) == 1, old
    src = src.replace(old, new)


sub('d = pd.read_csv(B + "fig7_final.csv")', f'd = pd.read_csv("{src_dir}/sharing_{sweep}.csv").rename(columns=dict(H_C_T="H_O_T", H_T_C="H_T_O", H_C="H_O", null_C_T="null_O_T", null_T_C="null_T_O"))')
sub('p = pd.read_csv(B + "panel_b.csv")', f'p = pd.read_csv("{src_dir}/sources_{sweep}.csv").rename(columns=dict(H_T_GC="H_T_GO"))\np = p[p.per_cell == p.epoch.map(lambda e: 120 if e < 250 else 40)]\nprint(p.groupby("epoch")[["I", "I_null", "H_T_GO", "n_event"]].agg(["mean", "count"]).round(3).to_string())\nprint(d.drop(columns="seed").agg(["mean", "std"]).round(2).T.to_string())')
src = src[:src.index('fig.savefig("/home')] + f'fig.savefig("{out}/fig_type_entropy.png", dpi=300)\nfig.savefig("{out}/fig_type_entropy.svg")\n'
exec(compile(src, "fig8", "exec"))
