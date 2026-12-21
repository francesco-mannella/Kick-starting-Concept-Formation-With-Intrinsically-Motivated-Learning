#!/usr/bin/env python
"""Write a sweep entry (entry.json), its media pack (p/<id>.json) and thumbnail strip (t/<id>.webp) for the Sweep gallery artifact."""
import argparse
import base64
import hashlib
import json
import re
import subprocess
from pathlib import Path

from PIL import Image

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--id", required=True)
p.add_argument("--name", required=True)
p.add_argument("--desc", default="")
p.add_argument("--date", required=True, help="YYYY-MM-DD, day of the last checkpoint")
p.add_argument("--sigma", type=float, required=True)
p.add_argument("--maps", required=True, help="sensory map update, e.g. adam or 'ema 1'")
p.add_argument("--prune", type=float, default=0.0)
p.add_argument("--kind", choices=["sweep", "pilot"], default="sweep")
p.add_argument("--seeds", required=True, help="range like 100-109")
p.add_argument("--bug", action="store_true", help="run with the shared-controller stepping bug")
p.add_argument("--figures", nargs="+", default=[], help="dirs with fig*.png, demo_*.gif, grasp_demo_*.gif, policy_map_seed_*.png, policy_weights_seed_*.png")
p.add_argument("--runs", nargs="+", default=[], help="roots with parasite_<seed>/simulations/parasite_<seed>/www or <seed>/ map folders")
p.add_argument("--wfigs", default=None, help="dir with <wprefix>_<seed>_<epoch>.png and trace_<wprefix>_<seed>.png")
p.add_argument("--wprefix", default=None)
p.add_argument("--out", required=True)
a = p.parse_args()

out = Path(a.out)
fdir = out / "f" / a.id
fdir.mkdir(parents=True, exist_ok=True)
lo, hi = (int(x) for x in a.seeds.split("-"))
seeds = list(range(lo, hi + 1))


def rel(path):
    return f"f/{a.id}/{path.name}"


def webp(src, name, side=2000):
    dst = fdir / f"{name}.webp"
    im = Image.open(src).convert("RGB")
    im.thumbnail((side, side), Image.LANCZOS)
    im.save(dst, "WEBP", quality=85, method=6)
    return rel(dst)


def video(src, name):
    dst = fdir / f"{name}.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-vf",
                    "scale=trunc(min(800\\,iw)/2)*2:-2:flags=lanczos,format=yuv420p",
                    "-c:v", "libx264", "-crf", "26", "-movflags", "+faststart", "-an", str(dst)], check=True)
    return rel(dst), webp(src, f"{name}p", 320)


def found(pattern):
    for d in a.figures:
        yield from sorted(Path(d).glob(pattern))


def fig_key(f):
    m = re.match(r"fig(\d+)", f.stem)
    return int(m.group(1)), f.stem


figs = []
for f in sorted({f.name: f for f in found("fig[0-9]*.png")}.values(), key=fig_key):
    cap = re.sub(r"^fig(\d+)", r"Fig \1", f.stem).replace("_", " ")
    figs.append({"f": webp(f, f.stem), "c": cap})

seen = set()


def unique(f):
    h = hashlib.md5(f.read_bytes()).hexdigest()
    if h in seen:
        return False
    seen.add(h)
    return True


demos = []
rx = re.compile(r"demo_ep(\d+)_(.+?)_stretch([\d.]+)_rot(\d+)_goal([\d-]+)_seed(\d+)rep(\d+)")
for f in found("demo_ep*.gif"):
    m = rx.match(f.stem)
    if not m or not unique(f):
        continue
    ep, obj, st, rot, goal, s, rep = m.groups()
    v, pst = video(f, f"d{len(demos) + 1:02d}")
    demos.append({"v": v, "p": pst, "s": int(s), "c": f"seed {s} · {obj} · rot {rot}° · goal {goal} · test ep {int(ep)}, rep {rep}"})

grasp = []
rx = re.compile(r"grasp_demo_(two_fingers|sustained_contact)_seed(\d+)_ep(\d+)_(.+?)_stretch([\d.]+)_rot(\d+)_eval(\d+)_goal(\d+)")
for f in found("grasp_demo_*.gif"):
    m = rx.match(f.stem)
    if not m or not unique(f):
        continue
    cat, s, ep, obj, st, rot, ev, goal = m.groups()
    v, pst = video(f, f"g{len(grasp) + 1:02d}")
    grasp.append({"v": v, "p": pst, "s": int(s), "k": cat.replace("_", " "), "c": f"seed {s} · {cat.replace('_', ' ')} · {obj} · rot {rot}° · goal {goal} · eval seed {ev}"})


def www(s):
    for r in map(Path, a.runs):
        for d in (r / f"parasite_{s:03d}/simulations/parasite_{s:03d}/www", r / str(s)):
            if (d / "visual_map.png").exists():
                return d


per = {}
for s in seeds:
    e = {}
    for key, pat in (("policy", f"policy_map_seed_{s}.png"), ("weights", f"policy_weights_seed_{s}.png")):
        hit = list(found(pat))
        if hit:
            e[key] = webp(hit[0], f"{key}_{s}")
    d = www(s)
    if d:
        for key, fn in (("visual", "visual_map"), ("proprio", "proprio_map"), ("touch", "ssensory_map")):
            if (d / f"{fn}.png").exists():
                e[key] = webp(d / f"{fn}.png", f"{key}_{s}", 1400)
    if a.wfigs:
        wd = Path(a.wfigs)
        e["wt"] = [{"f": webp(f, f"wt_{s}_{f.stem[-6:]}"), "c": f"epoch {int(f.stem[-6:])}"}
                   for f in sorted(wd.glob(f"{a.wprefix}_{s}_[0-9][0-9][0-9][0-9][0-9][0-9].png"))]
        tr = wd / f"trace_{a.wprefix}_{s}.png"
        if tr.exists():
            e["trace"] = webp(tr, f"trace_{s}")
    if e:
        per[str(s)] = e


first = per[next(iter(per))] if per else {}
ims = [Image.open(out / first[k]).convert("RGB") for k in ("policy", "visual", "touch") if k in first]
thumbs = None
if ims:
    for im in ims:
        im.thumbnail((240, 240), Image.LANCZOS)
    strip = Image.new("RGB", (sum(i.width for i in ims) + 8 * (len(ims) - 1), max(i.height for i in ims)), "white")
    x = 0
    for im in ims:
        strip.paste(im, (x, 0))
        x += im.width + 8
    (out / "t").mkdir(exist_ok=True)
    strip.save(out / "t" / f"{a.id}.webp", "WEBP", quality=80)
    thumbs = f"t/{a.id}.webp"
mime = {".webp": "image/webp", ".mp4": "video/mp4"}
pack = {rel(f): [mime[f.suffix], base64.b64encode(f.read_bytes()).decode()] for f in sorted(fdir.iterdir())}
(out / "p").mkdir(exist_ok=True)
(out / "p" / f"{a.id}.json").write_text(json.dumps(pack, separators=(",", ":")))

entry = {"id": a.id, "name": a.name, "desc": a.desc, "date": a.date, "sigma": a.sigma, "maps": a.maps,
         "prune": a.prune, "kind": a.kind, "seeds": a.seeds, "bug": a.bug,
         "figs": figs, "demos": demos, "grasp": grasp, "seed": per, "thumb": thumbs}
(out / "entry.json").write_text(json.dumps(entry))
if (out / "p" / f"{a.id}.json").stat().st_size > 30 * 2**20:
    print("WARNING: pack over 30 MiB, the artifact limit per file is 32 MiB")
print(f"{a.id}: pack {(out / 'p' / f'{a.id}.json').stat().st_size / 2**20:.1f} MB, {len(figs)} figs, {len(demos)} demos, {len(grasp)} grasp demos, {len(per)} seeds -> {out}")
