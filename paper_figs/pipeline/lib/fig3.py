import sys
# usage: run inside the final/ render folder; PYTHONPATH = src:tools/box2dsim
import os, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import plot_postures as pp
from SMGraphs import GraphManager
warnings.filterwarnings("default")

SEED, EPISODE, GOAL = [int(v) for v in sys.argv[1:4]]
# number of steps of the pursuit to show, up to its success event
STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else None
W, H = 10.25, 13.7
BOX = 3.0
FW, PS, TOPH = 1.55, 2.0, 5.5
COLS = [0.55 + i * (BOX + 0.27) for i in range(3)]

def layout(g, xlims=None, ylims=None):
    fig = plt.figure(figsize=(W, H))
    add = lambda x, y, w, h, **kw: fig.add_axes([x / W, y / H, w / W, h / H], **kw)
    axes = {}
    axes["label"] = add(0.06, 9.28, 2.12, 4.26, aspect="equal")
    axes["label"].set_axis_off()
    axes["video"] = add(2.30, 9.28, 6.04, 4.26, aspect="equal")
    axes["traces"] = add(0, 0, 0.1, 0.1)
    for i, k in enumerate(("visual", "proprio", "ssensory")):
        axes[k] = add(COLS[i], 3.42, BOX, BOX)
    for i, k in enumerate(("vmap", "pmap", "smap")):
        axes[k] = add(COLS[i], 0.04, BOX, BOX)
        axes[k].set_axis_off()
    return fig, axes, xlims, ylims, g.generate_sensor_points(40)

params = pp.run_parameters()
g = GraphManager(None, params)
df, has_sensors, weights = pp.load_and_process_data(trajectory_file="trajectory_df.csv")
seeds = np.sort(df.e_seed.unique())
rep = int(np.where(seeds == SEED)[0][0])
df["ets"] = df.groupby(["e_seed", "episode_id"]).cumcount()
trajectories = df[(df.e_seed == SEED) & (df.episode_id == EPISODE)].copy()
trajectory = trajectories[trajectories.goal_id == GOAL].iloc[:STEPS].copy()

pts = pp.arm_points(trajectory)
lo, hi = pts.min(0) - 0.2, pts.max(0) + 0.2
centre, half_h = (lo + hi) / 2, (hi - lo)[1] / 2
half_w = max((hi - lo)[0] / 2, half_h * 6.04 / 4.26)
half_h = half_w * 4.26 / 6.04
xl = np.array([centre[0] - half_w, centre[0] + half_w])
yl = np.array([centre[1] - half_h, centre[1] + half_h])

fig, axes, _, _, sensor_points = layout(g, xl, yl)
pp.setup_ax(axes, "video", xl, yl)
pp.SENSOR_OFFSET = 0.05
animator = pp.TrajectoryAnimator(params, 11, axes, fig, has_sensors, xl, yl, EPISODE, rep,
                                 trajectories=trajectories, weights=weights, sensor_points=sensor_points,
                                 g=g, wfile="weights.npy", fast=False, online=False, trail=12)
anim = animator.animate(trajectory)
anim._draw_was_started = True
anim._func(len(trajectory) - 1 + animator.end_steps)
fig.delaxes(axes["traces"])

LEFT, RIGHT, ROW = COLS[0], W - 0.15, 7.7
label = axes["label"]
for p in label.patches:
    if p.get_y() < 5: p.set_xy((p.get_x() + 10.1, p.get_y() + 10.1))
for im in label.images:
    e = im.get_extent()
    if e[2] < 5: im.set_extent([e[0] + 10.1, e[1] + 10.1, e[2] + 10.1, e[3] + 10.1])
for t in label.texts:
    tx, ty = t.get_position()
    if ty < 15: t.set_position((tx + 10.1, ty + 10.1))
rects = [p for p in label.patches]
ylo, yhi = min(p.get_y() for p in rects), max(p.get_y() + p.get_height() for p in rects)
frames_h = FW * (yhi - ylo) / 9.8
assert ROW + frames_h < H - 0.05, frames_h
for p in rects:
    p.set_clip_on(False)
label.set_aspect("auto"); label.set_xlim(0.1, 20.0); label.set_ylim(ylo, yhi)
label.set_position([LEFT / W, (ROW + TOPH - frames_h) / H, FW * 19.9 / 9.8 / W, frames_h / H])
video_x = LEFT
video_w = W - 0.6 - PS - 0.35 - video_x
lo, hi = pts.min(0) - 0.04, pts.max(0) + 0.04
scale = 0.85 * min(video_w / (hi - lo)[0], (TOPH - 0.6 - frames_h) / (hi - lo)[1])
video = axes["video"]
video.set_aspect("auto")
video.set_xlim(hi[0] + 0.6 / scale - video_w / scale, hi[0] + 0.6 / scale); video.set_ylim(lo[1] - 0.5 / scale, lo[1] - 0.5 / scale + TOPH / scale)
video.set_position([video_x / W, ROW / H, video_w / W, TOPH / H])
print("frames_h", round(frames_h, 3), "scale", round(scale, 3))

animator.episode_label.set_text(["triangle", "disc", "square"][EPISODE % 3] + "\nrotation " + (["112.5", "135", "157.5"] if EPISODE % 3 == 0 else ["0", "22.5", "45"])[EPISODE // 3 % 3] + chr(176)); animator.episode_label.set_fontsize(13)
animator.episode_label.set_position((1.0, 1.0))
animator.episode_label.set_verticalalignment("top")
tip = lambda i: pp.plot_polyline(np.degrees(trajectory[["d1", "d2", "d3", "d4", "d5"]].iloc[i].to_numpy()), [1, 1, 1, .5, .5])[1]
first = tip(0)
animator.start_text.set_position((first[:, 0].max() - 0.45, pts[:, 1].max() + 0.05))
dots = np.vstack([c.get_offsets()[np.broadcast_to(c.get_sizes(), len(c.get_offsets())) > 20] for c in video.collections if c.get_visible() and len(c.get_offsets()) and len(c.get_sizes()) and len(c.get_facecolor()) and np.allclose(c.get_facecolor()[0][:3], [1, 0, 0], atol=0.15)])
from touch_layout import HAND_INNER as _HI, INNER_COLOUR as _IC, OUTER_COLOUR as _OC
from matplotlib.colors import to_rgb as _rgb
_cols = np.array([_rgb(_IC) if f else _rgb(_OC) for f in _HI])
_sc = [c for c in video.collections if c.get_visible() and len(c.get_offsets()) and len(c.get_sizes()) and len(c.get_facecolor()) and np.allclose(c.get_facecolor()[0][:3], [1, 0, 0], atol=0.15)]
_act = [np.clip((np.broadcast_to(c.get_sizes(), len(c.get_offsets())) - 40) / 160, 0, None) * (np.broadcast_to(c.get_sizes(), len(c.get_offsets())) > 20) for c in _sc]
_amax = max(a.max() for a in _act)
for k, (c, a) in enumerate(zip(_sc, _act)):
    assert len(a) == len(_cols)
    last = k == len(_sc) - 1
    c.set_alpha(None)
    c.set_sizes(150 * np.minimum(a / _amax, 1))
    c.set_facecolor(np.column_stack([_cols, np.full(len(a), 0.9 if last else 0.18)]))
    c.set_edgecolor("none")
animator.touch_text.set_position((dots[:, 0].min(), dots[:, 1].min())); animator.touch_text.set_horizontalalignment('right'); ex, ey = animator.end_text.get_position(); animator.end_text.set_position((ex + 0.1, ey - 0.45))

goal = np.array([trajectory.prototype_y.iat[0], trajectory.prototype_x.iat[0]], float)
XP = W - 0.6 - PS
panels = [("Touch path", "touch", "#c44", XP, ROW + TOPH - 0.5 - PS), ("Proprioception path", "proprio", "#44c", XP, ROW + 0.45)]
for title, key, colour, x, y in panels:
    ax = fig.add_axes([x / W, y / H, PS / W, PS / H])
    if key == "touch": touch_ax = ax
    ax.set_title(title, fontsize=14, pad=6)
    if key == "proprio": ax.set_xlabel("map nodes (10 x 10)", fontsize=10, labelpad=3)
    ax.set_xlim(-0.6, 9.6); ax.set_ylim(-0.6, 9.6); ax.set_aspect("equal")
    ax.set_xticks(np.arange(10), []); ax.set_yticks(np.arange(10), []); ax.tick_params(length=0); ax.grid(color="#ddd", lw=0.8)
    ax.scatter(*goal, marker="h", s=520, fc="#cc4", ec="k", lw=0.8, zorder=1, label="goal")
    seq = trajectory[[key + "_y", key + "_x"]].to_numpy(float)
    change = np.r_[True, np.any(np.diff(seq, axis=0) != 0, axis=1)]
    start = np.flatnonzero(change)
    dwell = np.diff(np.r_[start, len(seq)])
    nodes = seq[start] + np.random.default_rng(1).uniform(-0.22, 0.22, (len(start), 2))
    nodes[-1] = seq[start][-1]
    alpha = np.clip(0.15 + 0.85 * (start - (len(seq) - 11)) / 5, 0.15, 1.0)
    rgb = matplotlib.colors.to_rgb(colour)
    for i in range(len(nodes) - 1):
        ax.plot(*nodes[i:i + 2].T, color=rgb, alpha=alpha[i + 1], lw=1.2 if alpha[i + 1] < 0.3 else 2.6, zorder=2 + i / 100)
    ax.scatter(*nodes[:-1].T, s=14 + 9 * dwell[:-1], c=[rgb + (v,) for v in alpha[:-1]], ec="none", zorder=4)
    ax.scatter(*nodes[0], s=110, marker="o", fc="white", ec=colour, lw=2, zorder=5, label="first step")
    ax.scatter(*nodes[-1], s=230, marker="*", fc=colour, ec="k", lw=0.6, zorder=6, label="last step")
mark = lambda **kw: matplotlib.lines.Line2D([], [], ls="none", **kw)
fig.legend([mark(marker="h", ms=16, mfc="#cc4", mec="k"), mark(marker="o", ms=10, mfc="white", mec="#555", mew=2), mark(marker="*", ms=15, mfc="#888", mec="k")],
           ["goal", "first step", "success event" if STEPS else "last step"], loc="upper center", bbox_to_anchor=((XP + PS / 2) / W, 7.82 / H), frameon=False, fontsize=11.5, labelspacing=0.4, handletextpad=0.2, borderpad=0.3)

from matplotlib.patches import Polygon, Rectangle
from touch_layout import HAND_INNER, INNER_COLOUR, OUTER_COLOUR, LINK_COLOUR, sensor_links
raw = np.load("weights.npy", allow_pickle=True)[0]
for name in ("pmap", "smap", "vmap"):
    ax = axes[name]
    ax.clear()
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_axis_off(); ax.set_aspect("equal")

prop = raw["proprio"].reshape(-1, 10, 10).transpose(1, 2, 0)
grips = [[g.generate_gripper(prop[i, j][-2:]) / [1, 2] for i in range(10)] for j in range(10)]
s = 0.86 / max(np.ptp(q, axis=0).max() for row in grips for q in row)
for j in range(10):
    for i in range(10):
        q = grips[j][i]
        q = s * (q - (q.max(0) + q.min(0)) / 2) + [j + 0.5, i + 0.5]
        axes["pmap"].plot(*q.T, c="black", lw=1.5, marker="o", ms=2.2, mew=0, solid_capstyle="round", zorder=2)

touch = np.clip(raw["ssensory"][:params.somatosensory_size], 0, None)
touch = touch.reshape(len(touch), 10, 10).transpose(1, 2, 0)
TMAX = touch.max(); print("Q", np.percentile(touch[touch>0], [50, 90, 99, 99.9]), touch.max(), (touch>0).mean())
links = sensor_links(params.obj_set)
def snap(points, polys):
    out = []
    for p in points:
        best = None
        for poly in polys:
            for a, b in zip(poly, np.roll(poly, -1, axis=0)):
                d = b - a; t = np.clip(np.dot(p - a, d) / np.dot(d, d), 0, 1); q = a + t * d
                dist = np.linalg.norm(p - q)
                if best is None or dist < best[0]: best = (dist, q)
        out.append(best[1])
    return np.array(out)
pts = snap(g.generate_sensor_points(len(HAND_INNER)), links)
everything = np.vstack(list(links) + [pts])
PW = min(np.linalg.norm(r_[1] - r_[0]) for r_ in links) if False else min(min(np.linalg.norm(np.roll(r_, -1, axis=0) - r_, axis=1)) for r_ in links)
from matplotlib.patches import Circle
mid, s = (everything.max(0) + everything.min(0)) / 2, 0.94 / np.ptp(everything, axis=0).max()
colours = np.where(HAND_INNER, INNER_COLOUR, OUTER_COLOUR)
for j in range(10):
    for i in range(10):
        shift = np.array([i + 0.5, j + 0.5])
        for rect in links:
            axes["smap"].add_patch(Polygon(s * (rect - mid) + shift, closed=True, fc=LINK_COLOUR, ec="#8d99a6", lw=0.4, alpha=0.55, zorder=4))
        xy = s * (pts - mid) + shift
        axes["smap"].scatter(*xy.T, s=1.2, c="#5f6b6d", lw=0, zorder=2)
        [axes["smap"].add_patch(Circle(xy_k, s * PW * np.sqrt(min(touch[j, i][k] / TMAX, 1)), fc=colours[k], ec="none", alpha=0.9, zorder=3)) for k, xy_k in enumerate(xy)]

channels = 1 if params.visual_binary or params.visual_gray else 3
side = int(np.sqrt(params.visual_size // channels))
vis = raw["visual"].reshape(side, side, channels, 10, 10).transpose(3, 0, 4, 1, 2)[::-1]
vis = np.clip(vis.reshape(side * 10, side * 10, channels), 0, 1)
assert channels == 1
axes["vmap"].imshow(vis[..., 0] if params.visual_gray else 1 - vis[..., 0], cmap="gray", vmin=0, vmax=1, extent=(0, 10, 0, 10), interpolation="none")

last = trajectory.iloc[-1]
marks = [(int(last.prototype_x), int(last.prototype_y), "yellow", -0.14, 2.6),
         (int(last.touch_x), int(last.touch_y), "red", 0.0, 1.6),
         (int(last.proprio_x), int(last.proprio_y), "blue", -0.07, 2.6)]
if len({m[:2] for m in marks}) == 1:
    marks = [m[:3] + (inset, 1.8) for m, inset in zip(marks, (-0.27, 0.03, -0.12))]
for name in ("pmap", "smap", "vmap"):
    ax = axes[name]
    for v in range(11):
        ax.plot([v, v], [0, 10], c="#c4c4c4", lw=0.5, zorder=0.5 if name != "vmap" else 1.5, clip_on=False)
        ax.plot([0, 10], [v, v], c="#c4c4c4", lw=0.5, zorder=0.5 if name != "vmap" else 1.5, clip_on=False)
    for px, py, colour, inset, lw in marks:
        for ec, width in (("black", lw + 1.2), (colour, lw)):
            ax.add_patch(Rectangle((py + inset, px + inset), 1 - 2 * inset, 1 - 2 * inset, fill=False, ec=ec, lw=width, zorder=10, clip_on=False))
fig.text((COLS[0] - 0.16) / W, (0.04 + BOX / 2) / H, "Representation grids", rotation=90, va="center", ha="center", fontsize=13)
print("marks", marks)

for t in [t for t in axes["proprio"].texts if t.get_text() == "Goal"]: t.remove()
fig.text((COLS[0] - 0.16) / W, (3.42 + BOX / 2) / H, "Goal", rotation=90, va="center", ha="center", fontsize=13)
axp = axes["proprio"]
for c_ in list(axp.collections): c_.remove()
ln_ = axp.lines[0]; ln_.set_linewidth(10); ln_.set_color("0.12"); ln_.set_solid_capstyle("round"); ln_.set_zorder(2)
xs_, ys_ = ln_.get_data()
axp.scatter(xs_, ys_, s=560, c="0.4", edgecolors="0.12", linewidths=2, zorder=3)
axs = axes["ssensory"]
for c_ in list(axs.collections): c_.remove()
axs.set_xlim(0, 1); axs.set_ylim(0, 1); axs.set_aspect("equal")
act = touch[int(last.prototype_x), int(last.prototype_y)]
for rect in links: axs.add_patch(Polygon(s * (rect - mid) + 0.5, closed=True, fc=LINK_COLOUR, ec="#8d99a6", lw=1.2, alpha=0.55, zorder=4))
xy_ = s * (pts - mid) + 0.5
axs.scatter(*xy_.T, s=35, c="#5f6b6d", lw=0, zorder=2)
[axs.add_patch(Circle(xy_k, s * PW * np.sqrt(min(act[k] / TMAX, 1)), fc=colours[k], ec="none", alpha=0.9, zorder=3)) for k, xy_k in enumerate(xy_)]
for k in ("proprio", "ssensory", "visual"):
    axes[k].set_title(axes[k].get_title(), fontsize=14); axes[k].set_ylabel(axes[k].get_ylabel(), fontsize=13)
for t in fig.findobj(matplotlib.text.Text):
    t.set_fontsize(t.get_fontsize() * 1.4)
for t in axes["label"].texts:
    t.set_fontsize(11)
video = axes["video"]
for line_ in list(video.lines):
    line_.remove()
from matplotlib.patches import Polygon as Link
chains = [pp.plot_polyline(np.degrees(row), [1, 1, 1, .5, .5]) for row in trajectory[["d1", "d2", "d3", "d4", "d5"]].to_numpy()]
print("chain shapes", np.shape(chains[0][0]), np.shape(chains[0][1]), np.round(chains[0][0], 2).tolist(), np.round(chains[0][1], 2).tolist())
def outline(chain, colour, lw, alpha, z, half=0.05):
    for part in chain:
        part = np.asarray(part)
        for a, b in zip(part[:-1], part[1:]):
            d = b - a; L = np.linalg.norm(d)
            if L < 1e-6: continue
            n = np.array([-d[1], d[0]]) / L * half
            video.add_patch(Link([a + n, b + n, b - n, a - n], closed=True, fill=False, ec=colour, lw=lw, alpha=alpha, zorder=z, joinstyle="miter"))
for i in range(5, len(chains) - 1, 5):
    outline(chains[i], "#777777", 0.8, 0.3, 2)
outline(chains[0], "#1a8a5a", 2.0, 1.0, 3)
outline(chains[-1], "#111111", 2.0, 1.0, 4)
for end, colour, style in ((0, "#eb6834", (0, (4, 1.5))), (-1, "#123f7a", "-")):
    path = np.array([c[1][end] for c in chains])
    video.plot(*path.T, color=colour, ls=style, lw=2.2, zorder=6)
    far = np.flatnonzero(np.linalg.norm(path - path[-1], axis=1) > 0.12)
    if len(far):
        video.annotate("", xy=path[far[-1] + 1], xytext=path[far[-1]], arrowprops=dict(arrowstyle="-|>", color=colour, lw=0, mutation_scale=18), zorder=7)
axes["video"].patch.set_visible(False); axes["label"].set_zorder(5)
for letter, x, y in (("a", 0.10, ROW + TOPH + 0.05), ("b", XP, ROW + TOPH + 0.05), ("c", 0.10, 6.95)):
    fig.text(x / W, y / H, letter, fontsize=24, fontweight="bold", va="bottom", ha="left")
for ax in fig.axes:
    lg = ax.get_legend()
    if lg is not None and "goal" in [t.get_text() for t in lg.get_texts()]: lg.set_loc("lower left")
fig.savefig("fig3_v2.png", dpi=300)
fig.savefig("fig3_v2.pdf", dpi=600)
