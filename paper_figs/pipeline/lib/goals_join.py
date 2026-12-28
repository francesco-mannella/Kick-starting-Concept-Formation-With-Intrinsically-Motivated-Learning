"""goals_join.py: joins the tables of single replications (goals/res_seed/<seed>/) into goals/res/, in the row order of goals_analyse.py"""
import pandas as pd
from config import AN, SEEDS

(AN / "goals/res").mkdir(parents=True, exist_ok=True)
for f in sorted((AN / f"goals/res_seed/{SEEDS[0]}").glob("*.csv")):
    d = pd.concat([pd.read_csv(AN / f"goals/res_seed/{s}/{f.name}", dtype=str, keep_default_na=False) for s in SEEDS])
    d = pd.concat([d[d.group == g] for g in ("agent", "parasite", "former")])
    assert len(d) == 3 * len(SEEDS)
    d.to_csv(AN / "goals/res" / f.name, index=False); print(f.name, len(d))
