from pathlib import Path
import numpy as np
R = Path.home() / "tmp/kss/ln/yoked/knorm2sigma3inv001gfb/analysis"
d = np.load(R / "grounding/agent_100_001499.npz"); a = np.load(R / "aff_records/aff_100.npz")
ep, t = d["episode"], d["t"]
print("rows", len(t), "episodes", len(np.unique(ep)), "t", t.min(), t.max())
for off in (-1, 0, 1):
    ok = (t + off >= 0) & (t + off < a["touch"].shape[1])
    print("offset", off, "touch mismatch", float((d["touch"][ok] != a["touch"][ep[ok], t[ok] + off]).any(1).mean()),
          "joint maxdiff mean", float(np.abs(d["joints"][ok] - a["joints"][ep[ok], t[ok] + off]).max(1).mean()))
def cat(x, th):
    l, r, o = (x[..., 6:20].max(-1) > th, x[..., 20:34].max(-1) > th, x[..., np.r_[0:6, 34:40]].max(-1) > th)
    return np.where(l & r, 3, np.where(l, 1, np.where(r, 2, np.where(o, 4, 0))))
real = cat(d["touch"], 0.5); hit = real > 0
for label, idx in (("x*10+y", d["touch_xy"][:, 0] * 10 + d["touch_xy"][:, 1]), ("y*10+x", d["touch_xy"][:, 1] * 10 + d["touch_xy"][:, 0])):
    pred = cat(d["proto"][idx.astype(int)], 0.5)
    print(label, "ceiling agreement at contact steps", float((pred[hit] == real[hit]).mean()))
print("chance (shuffled)", float((np.random.default_rng(0).permutation(cat(d["proto"][(d["touch_xy"][:,0]*10+d["touch_xy"][:,1]).astype(int)], .5)[hit]) == real[hit]).mean()))
