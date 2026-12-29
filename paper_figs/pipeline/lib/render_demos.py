"""Demo GIFs of the best replication of a sweep, two processes at a time: render_demos.py <demos_work> <work> <figures> <first-last>."""
import shutil, subprocess as sp, sys, time, types
from pathlib import Path

import pandas as pd

import policy_demos as p

src, work, figs, (lo, hi), N, PAR = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), map(int, sys.argv[4].split("-")), 20, 2
alive = []


def few(*a, **k):
    # render_reps starts all its processes at once
    while sum(q.poll() is None for q in alive) >= PAR:
        time.sleep(1)
    alive.append(sp.Popen(*a, **k)); return alive[-1]


p.subprocess = types.SimpleNamespace(Popen=few, STDOUT=sp.STDOUT, DEVNULL=sp.DEVNULL)
t = p.rank(src, range(lo, hi + 1), dict(min_steps=15, max_end=3.5, min_gain=1.5, min_directness=0.0, max_ratio=0.6))
print(t.to_string(index=False), flush=True)
seed = int(t.seed.iat[0]); shutil.copytree(src / f"seed_{seed}", work / f"seed_{seed}", dirs_exist_ok=True); store = p.checkpoint(work, seed)
p.render_reps(store, N, 300)
final = p.merge_reps(store, N)
s = pd.read_csv(store / "final_ckpt/eval/segment_scores.csv"); good = s[s.good]
u = good.sort_values("score", ascending=False).drop_duplicates(["episode", "node_x", "node_y"])
failed = p.render_gifs(final, [(int(r.episode), int(r.rep), int(r.goal)) for _, r in u.iterrows()], PAR)
out = work / "out"; out.mkdir(exist_ok=True); figs.mkdir(parents=True, exist_ok=True)
i = p.collect(final, good, out, seed)
for f in out.glob("*.gif"):
    shutil.copy(f, figs / f"demo_{f.name}")
print("DEMOS DONE seed", seed, len(i), i.groupby("object").size().to_dict() if len(i) else "", "failed", failed, flush=True)
sys.exit(not len(i))
