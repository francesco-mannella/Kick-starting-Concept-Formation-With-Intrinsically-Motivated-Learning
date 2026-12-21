import subprocess, sys
import pandas as pd
from config import SWEEP, OUT, PIPE


def show(title, frame):
    print(f"\n== {title}\n{frame.round(3).to_string()}")


subprocess.run([sys.executable, str(PIPE / "lib/sweep_numbers.py"), str(SWEEP)], check=True)
t = OUT / "tables"
for name, path, by in (("empowerment", OUT / "emp/emp2_1499_all.csv", "effect"), ("entropy sharing", t / "sharing_gray.csv", None),
                       ("information sources", t / "sources_gray.csv", ["epoch", "per_cell"]), ("events per replication", OUT / "fig6/events_lost_per_seed.csv", ["epoch", "condition"]),
                       ("reset, per arm", t / "reset_gfb_per_seed.csv", "arm"), ("goal sequences", OUT / "seq/seq_stats2.csv", None)):
    if not path.exists():
        print(f"\n== {name}: missing {path.name}, run its step first")
        continue
    d = pd.read_csv(path)
    show(name, d.groupby(by).mean(numeric_only=True) if by else d.drop(columns="seed").agg(["mean", "std"]).T)
