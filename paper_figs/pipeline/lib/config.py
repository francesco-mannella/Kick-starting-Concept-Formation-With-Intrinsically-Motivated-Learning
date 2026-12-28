import os
from pathlib import Path
import numpy as np

PIPE = Path(__file__).resolve().parent.parent
STUDY = Path(os.environ["STUDY"])
SWEEP = STUDY / "runs/sweep"
AN = STUDY / "analyses"
OUT = STUDY / "rebuild"
LAST = int(os.environ.get("LAST", 1499))
upto = lambda *e: [x for x in e if x < LAST] + [LAST]
SEEDS = [s for part in os.environ["SEEDS"].split(",") for a, _, b in [part.partition("-")] for s in range(int(a), int(b or a) + 1)]


def map_side():
    """Nodes per side of the maps, from the final weights of the first seed."""
    w = np.load(SWEEP / f"parasite_{SEEDS[0]}/simulations/parasite_{SEEDS[0]}/storage/{LAST:06d}/weights.npy", allow_pickle=True)[0]
    return int(round(w["policy"].shape[1] ** 0.5))
