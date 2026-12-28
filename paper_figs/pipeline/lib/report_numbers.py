import subprocess, sys
import pandas as pd
from scipy.stats import wilcoxon
from config import SWEEP, OUT, PIPE, LAST, upto


def show(title, frame):
    print(f"\n== {title}\n{frame.round(3).to_string()}")


subprocess.run([sys.executable, str(PIPE / "lib/sweep_numbers.py"), str(SWEEP)], check=True)
t = OUT / "tables"
for name, path, by in (("entropy sharing", t / "sharing_gray.csv", None),
                       ("information sources", t / "sources_gray.csv", ["epoch", "per_cell"]), ("events per replication", OUT / "fig6/events_lost_per_seed.csv", ["epoch", "condition"]),
                       ("reset, per arm", t / "reset_gfb_per_seed.csv", "arm"), ("goal sequences", OUT / "seq/seq_stats2.csv", None)):
    if not path.exists():
        print(f"\n== {name}: missing {path.name}, run its step first")
        continue
    d = pd.read_csv(path)
    show(name, d.groupby(by).mean(numeric_only=True) if by else d.drop(columns="seed").agg(["mean", "std"]).T)

c = OUT / "emp/touch_CG.csv"
if not c.exists():
    print("\n== control over effects: missing touch_CG.csv, run its step first")
else:
    d = pd.read_csv(c); V = ["HE", "C9", "C90", "G6", "G60", "C6", "C60", "G9", "G90"]
    show("control over effects, mean over seeds", d[d.epoch.isin([10, 50, LAST])].groupby(["epoch", "who"])[V].mean())
    by = lambda who, e: d[(d.who == who) & (d.epoch == e)].set_index("seed")
    rows = []
    for who in ("agent", "parasite"):
        for v in ("C9", "G6", "C6", "G9"):
            x = by(who, LAST); rows.append((who, f"{v} against null, {LAST}", wilcoxon(x[v], x[v + "0"]).pvalue))
        for v in ("HE", "C9", "G6", "C6", "G9"):
            for e0, e1 in ((10, 50), (50, LAST)):
                rows.append((who, f"{v} {e0} against {e1}", wilcoxon(by(who, e0)[v], by(who, e1)[v]).pvalue))
    for v in ("C9", "G6", "C6", "G9"):
        a, p = by("agent", LAST), by("parasite", LAST)
        rows.append(("agent-parasite", f"{v} above null, {LAST}", wilcoxon(a[v] - a[v + "0"], p[v] - p[v + "0"]).pvalue))
    show("control over effects, Wilcoxon signed-rank over seeds", pd.DataFrame(rows, columns=["who", "test", "p"]).set_index(["who", "test"]))
