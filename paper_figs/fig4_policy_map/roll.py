import pickle
from pathlib import Path
import numpy as np
import torch
from policy_map_glyphs import rollout, Main

torch.set_default_device("cpu")
R = Path.home() / "tmp/kss/ln/yoked/knorm2sigma3inv001gfb/parasite_107/simulations/parasite_107/storage/001499"
import __main__
__main__.Main = Main
main = np.load(R / "main.dump.npy", allow_pickle=True)[0]
main.params.use_wandb = False
policy = np.load(R / "weights.npy", allow_pickle=True)[0]["policy"]
layers = [10, 18, 26, 34, 42, 50]
glyphs = [rollout(main, policy[:, j], 4, layers) for j in range(100)]
pickle.dump(dict(glyphs=glyphs, layers=layers, policy=policy), open(Path.home() / "tmp/kss/ln/fig4_roll.pkl", "wb"))
print("done", len(glyphs))
