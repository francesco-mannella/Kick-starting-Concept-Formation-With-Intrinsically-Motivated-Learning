import sys
from pathlib import Path
import __main__
from SMMain import Main
import emp2
__main__.Main = Main
seed = int(sys.argv[1])
root = Path.home() / "tmp/kss/ln/yoked/knorm2sigma3inv001gfbgray"
a = emp2.Agent(root, seed, 1499, 0, 1, 200)
tr = a.run(raw=True)
tr.to_pickle(f"tr_{seed}.pkl")
a.ds.to_pickle(f"ds_{seed}.pkl")
print("DONE", seed, len(a.ds), tr.shape, list(tr.columns)[:3], [c for c in tr.columns if not (c.startswith("s") and c[1:].isdigit())])
