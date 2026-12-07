#!/usr/bin/env python
"""Add or replace a sweep entry in an artifact's downloaded data.json."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("data", help="data.json downloaded from the artifact (edited in place)")
p.add_argument("entry", help="entry.json written by tip_kinematics.py or map_flexibility.py")
a = p.parse_args()
data, entry = json.loads(Path(a.data).read_text()), json.loads(Path(a.entry).read_text())
data["sweeps"] = [s for s in data["sweeps"] if s["id"] != entry["id"]] + [entry]
Path(a.data).write_text(json.dumps(data))
