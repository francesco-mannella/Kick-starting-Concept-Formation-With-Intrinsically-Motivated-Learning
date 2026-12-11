#!/usr/bin/env python
"""Build the affordance page folder from the tip page's index.html, page_body.js and the sweep entries."""
import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOP = """<header class="top">
<h1>Behaviour-first affordance measure</h1>
<p>Movements are clustered first, without looking at the object categories. Then each score asks how much of a cluster is given away by the input before action, by the touch that follows, or by the 9 size x rotation cells. Computed from recordings already saved for each sweep; no new evaluations.</p>
<nav id="nav"></nav>
</header>
"""


def html(tip):
    cut = lambda a, b: tip[tip.index(a) : tip.index(b)]
    head = tip[: tip.index('<header class="top">')].replace("<title>Tip kinematics analyses</title>", "<title>Behaviour-first affordance measure</title>")
    head = head[: head.index("/* VOICE")] + head[head.index(":root{color-scheme") :]
    head = head.replace("table{border-collapse", "td a{color:var(--ink)}\ntable{border-collapse")
    return "".join((head, TOP, cut("<main id=", "<script>"), "<script>\n{\n", cut("const esc=", "const GR="), cut("let D;const nav", "const cell=v=>"),
                    cut("const zw=(inner", "const ln=(c,d)"), (HERE / "page_body.js").read_text(),
                    cut("const lb=document.getElementById('lb')", "function defs(rows,foot)"), tip[tip.index("let ORDBY='date';") :]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tip", required=True, help="index.html downloaded from the tip kinematics page")
    p.add_argument("--entries", required=True, help="Folder with <sweep>/entry.json and <sweep>/f/")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    (out / "f").mkdir(parents=True, exist_ok=True)
    sweeps = [json.loads(path.read_text()) for path in Path(a.entries).glob("*/entry.json")]
    sweeps.sort(key=lambda s: (s["date"] or "", s["id"]))
    for s in sweeps:
        for rel in s["figs"].values():
            shutil.copy(Path(a.entries, s["id"], rel), out / rel)
    (out / "data.json").write_text(json.dumps({"sweeps": sweeps}))
    (out / "index.html").write_text(html(Path(a.tip).read_text()))
    print(len(sweeps), "sweeps,", len(list((out / "f").iterdir())), "figures")


if __name__ == "__main__":
    main()
