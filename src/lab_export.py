#!/usr/bin/env python
"""Export episode trajectories for the Grasp3 Layout Lab and register the sweep in its index.html."""
import contextlib
import io
import json
from datetime import date
from pathlib import Path

import numpy as np

import episode_record as er
from size_effect import parse_seeds
from touch_layout import inner_slices


def glyphs(main):
    from early_measures import node_postures

    # list entry k is drawn in column k % 10, row k // 10; weight column n belongs to node (n // 10, n % 10)
    nodes = [(k % 10) * 10 + k // 10 for k in range(100)]
    with contextlib.redirect_stdout(io.StringIO()):
        postures = node_postures(main, main.controller, [50], nodes)[:, 0]
    out = []
    for k, q in enumerate(postures):
        base = np.array([k % 10, k // 10 + .5])
        fingers = []
        for i, j in ((3, 6), (5, 4)):
            mid = base + .32 * np.array([np.cos(q[i]), np.sin(q[i])])
            fingers.append((mid, mid + .35 * np.array([np.cos(q[i] + q[j]), np.sin(q[i] + q[j])])))
        (m1, t1), (m2, t2) = fingers
        out.append(np.round(np.concatenate([t1, m1, base, m2, t2]), 3).tolist())
    return out


def episodes(r):
    left, right = inner_slices(str(r["obj_set"]))
    out = []
    for i in range(len(r["ctx"])):
        touch, node = r["touch"][i], r["node"][i]
        hit = np.where((touch > 0).any(-1))[0]
        both = (touch[:, left].sum(-1) > 0) & (touch[:, right].sum(-1) > 0)
        changes = [0] + [t for t in range(1, len(node)) if (node[t] != node[t - 1]).any()]
        out.append(dict(ctx=int(r["ctx"][i]), rot=round(float(r["rot"][i]), 3), rot0=round(float(r["rot0"][i]), 3),
                        str=round(float(r["stretch"][i]), 3), touch=int(er.STEPS[hit[0]]) if len(hit) else 0, tc=len(hit), grasp=int(both.sum()),
                        th=np.round(r["joints"][i], 2).tolist(),
                        goals=[[int(er.STEPS[t]), int(node[t, 0]), int(node[t, 1])] for t in changes]))
    return out


def register(page, sid, name, seeds, meta):
    html = page.read_text()
    if f"\n  {sid}: " in html:
        return
    select = html.index(">", html.index('<select id="trSweep"')) + 1
    html = html[:select] + f'<option value="{sid}">{name}: 180 perturbed episodes per seed</option>' + html[select:]
    traj = json.dumps({"seeds": {str(s): {"url": f"traj/{sid}_{s}.json"} for s in seeds}})
    mark = "const DS = {\n"
    html = html.replace(mark, f'{mark}  {sid}: {{ {meta}, pos: "16.14,6.2", preset: 3, traj: {traj} }},\n', 1)
    page.write_text(html)


def main():
    p = er.common_parser(__doc__)
    p.add_argument("--index", help="Downloaded lab index.html to register the sweep in (edited in place)")
    a = p.parse_args()
    if not a.id.isidentifier():
        p.error("--id must be a valid JavaScript identifier")
    seeds = parse_seeds(a.seeds)
    er.record_all(a.root, seeds, a.epoch, ["lab"], a.out, a.parallel)
    traj = Path(a.out, "artifact", "lab", "traj")
    traj.mkdir(parents=True, exist_ok=True)
    for s in seeds:
        r = np.load(Path(a.out, "records", f"lab_{s}.npz"))
        j = dict(seed=s, map=glyphs(er.load_main(a.root, s, a.epoch)), eps=episodes(r))
        (traj / f"{a.id}_{s}.json").write_text(json.dumps(j, separators=(",", ":")))
        print(traj / f"{a.id}_{s}.json", flush=True)
    if a.index:
        params = er.load_main(a.root, seeds[0], a.epoch).params
        maps = f"ema {params.map_ema_eta:g}" if params.map_update == "ema" else params.map_update
        day = date.fromtimestamp((er.storage(a.root, seeds[0]) / f"{a.epoch:06d}" / "main.dump.npy").stat().st_mtime)
        meta = f'date: "{day}", sigma: {params.internal_sigma:g}, maps: "{maps}"'
        register(Path(a.index), a.id, a.name, seeds, meta)


if __name__ == "__main__":
    main()
