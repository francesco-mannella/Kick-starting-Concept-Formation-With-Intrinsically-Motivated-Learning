#!/usr/bin/env python
"""Add or replace a sweep entry in an artifact's downloaded data.json."""
import argparse
import json
import math
import re
from pathlib import Path


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return None if isinstance(x, float) and not math.isfinite(x) else x


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("data", help="data.json downloaded from the artifact (edited in place)")
p.add_argument("entry", help="entry.json written by tip_kinematics.py or map_flexibility.py")
p.add_argument("--date", help="YYYY-MM-DD training date (day of the last checkpoint), required when the entry has none")
a = p.parse_args()
data, entry = json.loads(Path(a.data).read_text()), json.loads(Path(a.entry).read_text())
entry["date"] = entry.get("date") or a.date
if not entry["date"]:
    p.error(f"{a.entry} has no date: pass --date YYYY-MM-DD")
# every page shows the same dated name, "YYYY-MM-DD · name"
entry["name"] = f"{entry['date']} · {re.sub(r'^\d{4}-\d{2}-\d{2} · ', '', entry['name'])}"
data["sweeps"] = [s for s in data["sweeps"] if s["id"] != entry["id"]] + [entry]
Path(a.data).write_text(json.dumps(clean(data), allow_nan=False))
