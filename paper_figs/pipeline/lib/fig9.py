from config import SEEDS
import json, sys
import pandas as pd
from config import SWEEP, OUT, PIPE

out = OUT / "fig9"
out.mkdir(parents=True, exist_ok=True)
e = pd.read_csv(SWEEP / "figures/early_learning_table.csv")
data = {}
for label in ("agent", "former parasite"):
    s = e[(e["panel"] == "epochs to reach success") & e["series"].str.fullmatch(label + r" \d+")]
    data[label] = {"reached": {r.series.split()[-1]: (None if pd.isna(r.epoch) else int(r.epoch)) for r in s.itertuples()}}
    for key, title in (("eval_episode_success_rate", "Success rate"), ("eval_early_contact", "Fraction of steps in contact")):
        w = e[(e["series"] == label) & e["panel"].str.replace("\n", " ").str.startswith(title)].astype({"epoch": int})
        data[label][key] = {"epoch": w["epoch"].tolist(), "mean": w["mean"].tolist(), "sd": w["sd"].tolist()}
    assert len(data[label]["reached"]) == len(SEEDS) and data[label]["eval_early_contact"]["epoch"]
(out / "fig9_data.json").write_text(json.dumps(data))
sys.argv = ["x", str(out / "fig9_data.json"), str(out)]
exec(compile((PIPE / "plot/replot_early.py").read_text(), "replot_early", "exec"), {"__name__": "__main__"})
