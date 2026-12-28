from config import STUDY, SWEEP, AN, OUT
import pickle
import sys
from pathlib import Path
import numpy as np
import torch
from policy_map_glyphs import rollout, Main

torch.set_default_device("cpu")
SEED, WHO = int(sys.argv[1]), sys.argv[2]
R = SWEEP / f"parasite_{SEED}/simulations/parasite_{SEED}/storage/001499"
import __main__
__main__.Main = Main
main = np.load(R / "main.dump.npy", allow_pickle=True)[0]
main.params.use_wandb = False
policy = np.load(R / dict(agent="weights.npy", parasite="weights-parasite.npy")[WHO], allow_pickle=True)[0]["policy"]
layers = [10, 18, 26, 34, 42, 50]
glyphs = [rollout(main, policy[:, j], 4, layers) for j in range(100)]
pickle.dump(dict(glyphs=glyphs, layers=layers, policy=policy), open(f"roll_{WHO}.pkl", "wb"))
print("done", len(glyphs))
