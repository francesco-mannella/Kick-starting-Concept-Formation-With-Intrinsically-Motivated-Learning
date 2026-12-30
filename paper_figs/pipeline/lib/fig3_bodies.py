"""usage: fig3_bodies.py ENV_SEED EPISODE, inside the final/ render folder: replays the episode and writes the outlines of all bodies at every step (bodies.json)"""
import json
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import __main__
from SMMain import Main
from SMEnv import SMEnv
from storage import StorageManager
__main__.Main = Main

SEED, EPISODE = int(sys.argv[1]), int(sys.argv[2])
rec = {}
step = SMEnv.step


def recorded(self, action):
    o = step(self, action)
    rec.setdefault(id(self), []).append({
        name: [[[round(float(c), 4) for c in body.transform * p] for p in f.shape.vertices] for f in body.fixtures if hasattr(f.shape, "vertices")]
        for name, body in self.b2d_env.sim.bodies.items()})
    return o


SMEnv.step = recorded
main = np.load("main.dump.npy", allow_pickle=True)[0]
main.sm = StorageManager("x", Path(tempfile.mkdtemp()))
main.params.use_wandb = False
tr = main.evaluation_episodes(epoch=main.epoch, suffix="_", save_stats=False, n_episodes=main.params.tests, render=None, e_seed=SEED)[1]
old = pd.read_csv("trajectory_df.csv")
ids = sorted(old.episode_id.unique())
assert len(rec) == len(ids)
a, b = tr[tr.episode_id == EPISODE], old[old.episode_id == EPISODE]
cols = ["d1", "d2", "d3", "d4", "d5", "goal_id", "match"] + [f"s{i}" for i in range(40)]
assert np.allclose(a[cols].to_numpy(float), b[cols].to_numpy(float), atol=1e-6)
steps = list(rec.values())[ids.index(EPISODE)]
json.dump(steps[len(steps) - len(b):], open("bodies.json", "w"), separators=(",", ":"))
print("bodies", list(steps[-1]), "steps", len(steps), "rows", len(b))
