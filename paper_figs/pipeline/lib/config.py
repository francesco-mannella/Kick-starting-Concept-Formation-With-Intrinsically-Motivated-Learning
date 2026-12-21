import os
from pathlib import Path

PIPE = Path(__file__).resolve().parent.parent
STUDY = Path(os.environ["STUDY"])
SWEEP = STUDY / "runs/sweep"
AN = STUDY / "analyses"
OUT = STUDY / "rebuild"
SEEDS = [s for part in os.environ["SEEDS"].split(",") for a, _, b in [part.partition("-")] for s in range(int(a), int(b or a) + 1)]
