from config import STUDY, SWEEP, AN, OUT, LAST
import pickle
import sys
from pathlib import Path
import numpy as np
import torch
from policy_map_glyphs import rollout, Main

torch.set_default_device("cpu")
SEED = int(sys.argv[1])
R = SWEEP / f"parasite_{SEED}/simulations/parasite_{SEED}/storage/{LAST:06d}"
import __main__
__main__.Main = Main
main = np.load(R / "main.dump.npy", allow_pickle=True)[0]
main.params.use_wandb = False
policy = np.load(R / "weights.npy", allow_pickle=True)[0]["policy"]
layers = [10, 18, 26, 34, 42, 50]
glyphs = [rollout(main, policy[:, j], 4, layers) for j in range(policy.shape[1])]
pickle.dump(dict(glyphs=glyphs, layers=layers, policy=policy), open("fig4_roll.pkl", "wb"))
print("done", len(glyphs))
