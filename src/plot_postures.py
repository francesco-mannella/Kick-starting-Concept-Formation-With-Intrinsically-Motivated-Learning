#!/usr/bin/env python
"""Visualization module for trajectory animation with weight maps."""

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import os

import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon, Rectangle
from PIL import Image
from scipy.interpolate import splev, splprep

from params import Parameters
from SMGraphs import GraphManager
from touch_layout import HAND_INNER, HAND_LINKS, HAND_POINTS, INNER_COLOUR, LINK_COLOUR, OUTER_COLOUR


def run_parameters():
    for folder in (Path.cwd(), Path.cwd().parent):
        dump = folder / "main.dump.npy"
        if dump.is_file():
            import __main__
            from SMMain import Main

            __main__.Main = Main
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return np.load(dump, allow_pickle=True)[0].params
    return Parameters()
from SMMain import build_episode_dataset


warnings.filterwarnings("error")

RENDER_CROP = (slice(99, 280), slice(52, 233))
VIDEO_ASPECT = 1.5
GRIPPER_HALF_BASE = 0.0913
SENSOR_OFFSET = 0.04


def generate_offset_points(points, distance=0.05):
    """Generate points offset by perpendicular normals."""
    points = np.asarray(points, dtype=float)
    n = len(points)
    if n < 2:
        return points.copy() if n == 1 else np.empty((0, 2), dtype=float)

    p_prev = np.empty_like(points)
    p_next = np.empty_like(points)
    p_prev[0], p_prev[1:] = points[0], points[:-1]
    p_next[-1], p_next[:-1] = points[-1], points[1:]

    d = p_next - p_prev
    lengths = np.hypot(d[:, 0], d[:, 1])
    nonzero = lengths > 0

    normals = np.zeros_like(d)
    normals[nonzero, 0] = -d[nonzero, 1] / lengths[nonzero]
    normals[nonzero, 1] = d[nonzero, 0] / lengths[nonzero]

    return points + normals * distance


def crop_to_content(*frames, pad=10):
    """Crop frames to a common square window centred on the non-white content."""
    mask = np.any([(f[..., :3] < 235).any(-1) for f in frames], axis=0)
    ys, xs = np.where(mask)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = max(ys.max() - ys.min(), xs.max() - xs.min()) / 2 + pad
    h, w = frames[0].shape[:2]
    half = min(half, h / 2, w / 2)
    y0 = int(np.clip(cy - half, 0, h - 2 * half))
    x0 = int(np.clip(cx - half, 0, w - 2 * half))
    win = (slice(y0, y0 + int(2 * half)), slice(x0, x0 + int(2 * half)))
    return [f[win] for f in frames]


def interp(points, n=10):
    """Interpolate points using B-spline."""
    tck, _ = splprep(points.T, s=0)
    return np.vstack(splev(np.linspace(0, 1, n), tck)).T


def plot_polyline(angles, lengths):
    """Compute arm and gripper coordinates from joint angles."""
    angles = np.array(angles)
    angles[0] += 90
    angles[-2:] *= [-1, 1]

    def compute_coords(ang):
        angle_sum = np.cumsum(np.radians(ang))
        x, y = np.zeros(len(ang) + 1), np.zeros(len(ang) + 1)
        x[1:] = lengths * np.cos(angle_sum)
        y[1:] = lengths * np.sin(angle_sum)
        return np.vstack((np.cumsum(x), np.cumsum(y))).T

    arm_coords = compute_coords(angles)
    angles[-2:] *= -1
    x2y2 = compute_coords(angles)[-3:]

    link = arm_coords[-3] - arm_coords[-4]
    normal = np.array([-link[1], link[0]]) / np.linalg.norm(link)
    offset = GRIPPER_HALF_BASE * lengths[0] * normal
    grip_coords = np.vstack(
        [
            arm_coords[-2:][::-1] + offset,
            x2y2[:1] + offset,
            x2y2[:1] - offset,
            x2y2[1:] - offset,
        ]
    )

    return arm_coords[:-2], grip_coords


def get_sensors_coords(grip_coords, n=20):
    """Get sensor coordinates around gripper."""
    n_2 = n // 2
    pts1 = interp(generate_offset_points(grip_coords, -SENSOR_OFFSET), n)[::-1]
    pts2 = interp(generate_offset_points(grip_coords, SENSOR_OFFSET), n)
    return np.vstack([pts1[n_2:], pts2, pts1[:n_2]])


class ProprioceptionPlot:
    """Handles proprioceptive weight visualization."""

    def __init__(self, axes, weights, g):
        self.weights = weights
        self.g = g
        if isinstance(axes, dict):
            self.ax = axes["proprio"]
        else:
            self.ax = axes
        self._init_plot()

    def _init_plot(self):
        self.ax.clear()
        self.ax.set_xlim(-0.2, 0.8)
        self.ax.set_ylim(-0.8, 0.8)
        self.ax.set_axis_off()
        self.scatter = self.ax.scatter([], [], c="black")
        (self.line,) = self.ax.plot([], [], c="black")

    def update(self, px, py):
        angles = self.weights["proprio"][px, py]
        grip = self.g.generate_gripper(angles)
        self.scatter.set_offsets(grip)
        self.line.set_data(grip[:, 0], grip[:, 1])


class SomatosensoryPlot:
    """Handles somatosensory weight visualization."""

    def __init__(self, axes, weights, sensor_points):
        self.weights = weights
        self.sensor_points = sensor_points
        if isinstance(axes, dict):
            self.ax = axes["ssensory"]
        else:
            self.ax = axes
        self._init_plot()

    def _init_plot(self):
        self.ax.clear()
        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(-0.5, 1.5)
        self.ax.set_axis_off()
        self.colours = None
        if len(self.sensor_points) == len(HAND_POINTS) and np.allclose(self.sensor_points, HAND_POINTS):
            for rect in HAND_LINKS:
                self.ax.add_patch(Polygon(rect, closed=True, fc=LINK_COLOUR, ec="#aeb6bf", lw=0.8, zorder=0))
            self.colours = np.where(HAND_INNER, INNER_COLOUR, OUTER_COLOUR)
        self.scatter_active = self.ax.scatter([], [], c="black")
        self.scatter_base = self.ax.scatter(*self.sensor_points.T, c="black" if self.colours is None else "#7f8c8d", s=0.1 if self.colours is None else 3)

    def update(self, px, py):
        sensors = self.weights["ssensory"][px, py]
        idcs = np.where(sensors > 1e-5)[0]
        self.scatter_active.set_offsets(self.sensor_points[idcs])
        self.scatter_active.set_sizes(0.5 + 60 * sensors[idcs])
        if self.colours is not None:
            self.scatter_active.set_facecolors(self.colours[idcs])
            self.scatter_active.set_edgecolors("none")


class RetinaPlot:
    """Handles visual/retina weight visualization."""

    def __init__(self, axes, weights, params):
        self.weights = weights
        self.gray = getattr(params, "visual_gray", False)
        self.ax = axes["visual"]
        self._init_plot()

    def _init_plot(self):
        self.ax.clear()
        self.ax.set_axis_off()
        side, _, channels = self.weights["visual"].shape[2:5]
        dummy = np.zeros((side, side))
        self.image = self.ax.imshow(
            dummy, aspect="auto", cmap=(plt.cm.gray if self.gray else plt.cm.gray_r) if channels == 1 else None, vmin=0.0, vmax=1.0
        )

    def update(self, px, py):
        retina = self.weights["visual"][py, px]
        retina = np.clip(retina, 0.0, 1.0)
        if retina.shape[-1] == 1:
            retina = retina[..., 0]
        self.image.set_data(retina)


class MapPlot:
    """Handles weight map visualization with markers."""

    def __init__(self, ax, g, wfile, map_type, font_size):
        self.ax = ax
        self.g = g
        self.wfile = wfile
        self.map_type = map_type
        self.font_size = font_size
        self.markers = []
        params = g.params
        single = getattr(params, "visual_binary", False) or getattr(params, "visual_gray", False)
        self.tile = int(np.sqrt(params.visual_size // (1 if single else 3))) * (4 if single else 1)
        self.side = int(np.sqrt(params.internal_size))
        self._init_plot()

    def _init_plot(self):
        self.ax.clear()
        self.ax.set_axis_off()
        if self.map_type == "visual":
            self.g.visual_map(ax=self.ax, wfile=self.wfile)
        elif self.map_type == "proprio":
            self.g.proprio_map(ax=self.ax, wfile=self.wfile)
        elif self.map_type == "somatosensory":
            self.g.somatosensory_map(ax=self.ax, wfile=self.wfile)

        self.ax.set_aspect("equal")
        xlims = self.ax.get_xlim()
        ylims = self.ax.get_ylim()
        xrng = np.ptp(xlims)
        yrng = np.ptp(ylims)

        if self.map_type != "visual":
            self.ax.set_xlim(-xrng * 0.05, xrng * 1.05)
            self.ax.set_ylim(-yrng * 0.05, yrng * 1.05)
        else:
            self.ax.set_xlim(-0.5 - xrng * 0.05, -0.5 + xrng * 1.05)
            self.ax.set_ylim(-0.5 + yrng * 1.05, -0.5 - yrng * 0.05)

        self._create_markers()

    def _create_markers(self):
        for m in self.markers:
            for p in m:
                p.remove()
        self.markers = []

        colors = ["yellow", "red", "blue"]
        for _ in range(3):
            bg_rect = Rectangle((0, 0), 1, 1, lw=2, fc="#0000", ec="black", visible=False)
            fg_rect = Rectangle((0, 0), 1, 1, lw=1, fc="#fff0", ec="black", visible=False)
            self.ax.add_patch(bg_rect)
            self.ax.add_patch(fg_rect)
            self.markers.append((bg_rect, fg_rect))

        for i, (bg, fg) in enumerate(self.markers):
            fg.set_edgecolor(colors[i])

    def _update_marker(self, idx, point, width, height, lw=None):
        bg_rect, fg_rect = self.markers[idx]

        w = width + width * 0.1 * (lw or 0)
        h = height + height * 0.1 * (lw or 0)
        pt = point - width * 0.05 * (lw or 0)

        bg_rect.set_xy(pt - 0.5)
        bg_rect.set_width(w)
        bg_rect.set_height(h)
        bg_rect.set_linewidth(2 + (lw or 0))
        bg_rect.set_visible(True)

        fg_rect.set_xy(pt - 0.5)
        fg_rect.set_width(w)
        fg_rect.set_height(h)
        fg_rect.set_linewidth(1 if lw is None else lw)
        fg_rect.set_visible(True)

    def update(self, px, py, tx, ty, ax, ay):
        if self.map_type == "visual":
            t = self.tile
            self._update_marker(0, np.array([py, self.side - 1 - px]) * t + 0.5, t, t, lw=2)
            self._update_marker(1, np.array([ty, self.side - 1 - tx]) * t + 0.5, t, t)
            self._update_marker(2, np.array([ay, self.side - 1 - ax]) * t + 0.5, t, t)
        else:
            self._update_marker(0, np.array([py, px]) + 0.5, 1, 1, lw=2)
            self._update_marker(1, np.array([ty, tx]) + 0.5, 1, 1)
            self._update_marker(2, np.array([ay, ax]) + 0.5, 1, 1)


def load_and_process_data(trajectory_file="trajectories.csv", weight_file="weights.npy"):
    """Load trajectory and weight data, reshape weights appropriately."""
    df = pd.read_csv(trajectory_file)
    has_sensors = "s0" in df.columns
    weights = np.load(weight_file, allow_pickle=True)[0]

    dim, nodes = weights["proprio"].shape
    map_side = int(np.sqrt(nodes))
    weights["proprio"] = weights["proprio"].reshape(dim, map_side, map_side)
    weights["proprio"] = weights["proprio"].transpose(1, 2, 0)[:, :, -2:]

    weights["ssensory"] = weights["ssensory"][:40]
    dim = weights["ssensory"].shape[0]
    weights["ssensory"] = weights["ssensory"].reshape(dim, map_side, map_side)
    weights["ssensory"] = weights["ssensory"].transpose(1, 2, 0)

    n_visual = weights["visual"].shape[0]
    side3 = int(round((n_visual / 3) ** 0.5))
    channels = 3 if 3 * side3**2 == n_visual else 1
    side = side3 if channels == 3 else int(round(n_visual**0.5))
    weights["visual"] = weights["visual"].reshape(side, side, channels, map_side, map_side)
    weights["visual"] = weights["visual"].transpose(4, 3, 0, 1, 2)

    return df, has_sensors, weights


def arm_points(df):
    angles = np.degrees(df[["d1", "d2", "d3", "d4", "d5"]].to_numpy())
    return np.vstack(
        [np.vstack(plot_polyline(a.copy(), [1, 1, 1, 0.5, 0.5])) for a in angles]
    )


def arm_limits(trajectory, margin=0.15):
    """Square limits fitted to the arm and gripper over all frames of the displayed trajectory."""
    points = arm_points(trajectory)
    lo, hi = points.min(0), points.max(0)
    half = (hi - lo).max() / 2 + margin
    cx, cy = (lo + hi) / 2
    return np.array([cx - half, cx + half]), np.array([cy - half, cy + half])


def create_figure_layout(g, xlims=None, ylims=None):
    """Create figure with subplot grid layout."""
    if xlims is None:
        xlims, ylims = np.array([-2, 4]), np.array([-3, 3])
    gridsize = (5, 3)
    ratio = gridsize[0] / gridsize[1]
    dim = 8

    fig = plt.figure(figsize=(dim, dim * ratio))

    axes = {}
    for name, pos in [("pmap", [4, 0]), ("smap", [4, 1]), ("vmap", [4, 2])]:
        axes[name] = plt.subplot2grid(gridsize, pos, 1, 1, fig=fig)
        axes[name].set_axis_off()

    titles = {
        "proprio": "Proprioception",
        "ssensory": "Somatosensory",
        "visual": "Foveal vision",
    }
    for i, (name, title) in enumerate(titles.items()):
        axes[name] = plt.subplot2grid(gridsize, [3, i], 1, 1, fig=fig)
        axes[name].set_title(title)

    sensor_points = g.generate_sensor_points(40)

    axes["video"] = plt.subplot2grid(gridsize, [0, 1], 3, 2, fig=fig, aspect="equal")
    axes["label"] = plt.subplot2grid(gridsize, [0, 0], 2, 1, fig=fig, aspect="equal")
    axes["label"].set_axis_off()

    axes["traces"] = plt.subplot2grid(gridsize, [2, 0], 1, 1, fig=fig, aspect="equal")
    map_side = int(np.sqrt(g.params.internal_size))
    axes["traces"].set_xlim(-0.5, map_side - 0.5)
    axes["traces"].set_ylim(-0.5, map_side - 0.5)
    axes["traces"].set_xticks(np.arange(map_side), [])
    axes["traces"].set_yticks(np.arange(map_side), [])
    axes["traces"].grid()

    fig.tight_layout(pad=0.1)
    return fig, axes, xlims, ylims, sensor_points


def setup_ax(axes, key, xlims=None, ylims=None):
    """Clear and configure axis limits."""
    ax = axes[key]
    ax.clear()
    if xlims is not None:
        ax.set_xlim(xlims)
    if ylims is not None:
        ax.set_ylim(ylims)
    ax.set_axis_off()


class BaseTrajectoryAnimator:
    """Base class for trajectory animation with common functionality."""

    COLORS = {"goal": "#cc4", "touch": "#c44", "proprio": "#44c"}
    GIF_NAME_TEMPLATE = "e{episode_id:02d}_g{goal_id:02d}_r{rep}_{px}{py}"

    def __init__(self, fig, ax, episode_id, rep, xlims=None, ylims=None, end_steps=40):
        self.fig = fig
        self.ax = ax
        self.xlims = xlims
        self.ylims = ylims
        self.episode_id = episode_id
        self.rep = rep
        self.end_steps = end_steps
        self.lines1, self.lines2 = [], []
        self.traces = {}
        self._initialized = False
        self.anim = None

        if xlims is not None:
            self.ax.set_xlim(xlims)
        if ylims is not None:
            self.ax.set_ylim(ylims)

    def _create_arm_lines(self, ax, n):
        """Create arm and gripper line artists."""
        for _ in range(n):
            (line1,) = ax.plot([], [], c="black", marker="o", zorder=-100 + n)
            (line2,) = ax.plot([], [], c="black", marker="o", zorder=-100 + n)
            self.lines1.append(line1)
            self.lines2.append(line2)

    def _remove_lines(self):
        """Remove arm and gripper lines."""
        for line in self.lines1 + self.lines2:
            line.remove()
        self.lines1, self.lines2 = [], []

    def clear(self):
        """Clear all animation artists."""
        for line in self.lines1 + self.lines2:
            line.set_data([], [])

    def _prepare_animation_data(self, trajectory):
        """Prepare common animation data from trajectory."""
        n = trajectory.shape[0]
        ts_vals = trajectory.ts.to_numpy()
        data = trajectory.iloc[:, 1:6].to_numpy()
        indices = ts_vals.astype(int)
        all_angles = np.degrees(data[indices])
        polylines = [plot_polyline(ang, [1, 1, 1, 0.5, 0.5]) for ang in all_angles]
        alphas = 0.01 + 0.99 * np.exp(-np.linspace(-2.3, 0, n) ** 2)
        return n, polylines, alphas

    def get_output_name(self, goal_id, px, py):
        """Generate output filename for animation."""
        return self.GIF_NAME_TEMPLATE.format(
            episode_id=self.episode_id, goal_id=goal_id, rep=self.rep, px=px, py=py
        )

    def save_animation(self, goal_id, px, py, fps=20):
        """Save animation as GIF and PNG."""
        name = self.get_output_name(goal_id, px, py)
        writer = matplotlib.animation.PillowWriter(fps=fps, metadata=["loop", "1"])

        demos = Path("demos")
        self.anim.save(filename=demos / f"{name}.gif", writer=writer)
        self.fig.savefig(demos / f"final_{name}.png", dpi=300)

    def show(self):
        """Display animation interactively."""
        plt.show()


class SimpleTrajectoryAnimator(BaseTrajectoryAnimator):
    """Handles simplified trajectory animation showing only arm traces."""

    def _init_artists(self, n):
        """Initialize plot artists for animation."""
        self._create_arm_lines(self.ax, n)
        for line in self.lines1 + self.lines2:
            line.set_markersize(line.get_markersize() / 5)
        self._initialized = True

    def _clear_artists(self):
        """Remove all existing artists."""
        self._remove_lines()
        self._initialized = False

    def animate(self, trajectory):
        """Create and return animation for trajectory."""
        n, polylines, alphas = self._prepare_animation_data(trajectory)
        alphas = 0.01 + 0.99 * np.exp(-np.linspace(-2, 0, n) ** 2)

        if not self._initialized or len(self.lines1) != n:
            self._clear_artists()
            self._init_artists(n)

        total_frames = n + self.end_steps

        def update(frame_idx):
            data_idx = min(frame_idx, n - 1)
            artists = []
            for i in range(data_idx + 1):
                arm_coords, grip_coords = polylines[i]
                self.lines1[i].set_data(arm_coords[:, 0], arm_coords[:, 1])
                self.lines1[i].set_alpha(alphas[i])
                self.lines2[i].set_data(grip_coords[:, 0], grip_coords[:, 1])
                self.lines2[i].set_alpha(alphas[i])
                artists.extend([self.lines1[i], self.lines2[i]])
            return artists

        self.anim = FuncAnimation(
            self.fig, update, frames=total_frames, interval=50, blit=True, repeat=False
        )
        return self.anim


class TrajectoryAnimator(BaseTrajectoryAnimator):
    """Handles trajectory animation with visual feedback."""

    def __init__(
        self,
        params,
        font_size,
        axes,
        fig,
        has_sensors,
        xlims,
        ylims,
        episode_id,
        rep,
        trajectories,
        weights,
        sensor_points,
        g,
        wfile,
        fast=True,
        end_steps=40,
        online=False,
        trail=12,
    ):
        """Initialize the trajectory animator."""
        super().__init__(fig, axes.get("video"), episode_id, rep, xlims, ylims, end_steps)
        self.axes = axes
        self.has_sensors = has_sensors
        self.font_size = font_size
        self.fast = fast
        self.params = params
        self.trajectories = trajectories
        self.weights = weights
        self.sensor_points = sensor_points
        self.g = g
        self.wfile = wfile
        self.online = online
        self.trail = trail

        self.scatters = []
        self.reps = {}
        self.episode_df, self.conditions_df = build_episode_dataset(params)

        self.proprio_plot = ProprioceptionPlot(axes, weights, g)
        self.somato_plot = SomatosensoryPlot(axes, weights, sensor_points)
        self.retina_plot = RetinaPlot(axes, weights, params)

        self.vmap_plot = MapPlot(axes["vmap"], g, wfile, "visual", font_size)
        self.pmap_plot = MapPlot(axes["pmap"], g, wfile, "proprio", font_size)
        self.smap_plot = MapPlot(axes["smap"], g, wfile, "somatosensory", font_size)

    def _init_artists(self, n, episode_id, trajectory):
        """Initialize plot artists for animation."""
        video_ax = self.axes["video"]
        traces_ax = self.axes["traces"]

        self._create_arm_lines(video_ax, n)

        if self.has_sensors:
            for _ in range(n):
                scatter = video_ax.scatter([], [], c="red", ec="k", lw=0.5, zorder=300)
                self.scatters.append(scatter)

        self._init_traces(traces_ax, n)
        self._init_reps(traces_ax)
        traces_ax.legend(
            loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False,
            fontsize=8, handletextpad=0.2, columnspacing=0.8,
        )

        self.start_text = video_ax.text(0, 0, "", fontsize=self.font_size + 1, weight="bold", color="#0f8a5f", ha="center", va="bottom", zorder=500, bbox=dict(fc="w", ec="none", alpha=0.8, pad=1))
        self.end_text = video_ax.text(0, 0, "", fontsize=self.font_size + 1, weight="bold", color="k", ha="center", va="bottom", zorder=500, bbox=dict(fc="w", ec="none", alpha=0.8, pad=1))
        self.touch_text = video_ax.text(0, 0, "", fontsize=self.font_size + 1, weight="bold", color="#c00", ha="center", va="bottom", zorder=500, bbox=dict(fc="w", ec="none", alpha=0.8, pad=1))

        self._init_labels(self.axes["label"], trajectory, episode_id)
        self._initialized = True

    def _init_traces(self, ax, n):
        """Initialize trace lines."""
        trace_keys = [("g", "goal"), ("ss", "touch"), ("p", "proprio")]
        self.traces = {
            k: [ax.plot([999], [999], c=self.COLORS[c], solid_capstyle="round")[0] for _ in range(n - 1)]
            for k, c in trace_keys
        }

    def _init_reps(self, ax):
        """Initialize representation scatter plots."""
        configs = [
            ("g", "h", "goal", "goal"),
            ("ss", "*", "touch", "somato"),
            ("p", "*", "proprio", "proprio"),
        ]
        for key, marker, color_key, label in configs:
            self.reps[key] = ax.scatter(
                999,
                999,
                marker=marker,
                fc=self.COLORS[color_key],
                ec="#000",
                lw=0.5,
                s=300,
                label=label,
            )

    def _get_frame_from_trajectory(self, episode_id, trajectory, save=False):
        """Extract frame from GIF based on trajectory data."""
        tss = trajectory.ets.iloc[0]
        tsl = trajectory.ets.iloc[-1]
        t_tot_frames = self.trajectories.shape[0]

        episode_dir = Path("episodes")
        episode_file = episode_dir / f"episode_{episode_id}_{self.rep}.gif"

        frames_dir = Path("goal_frames")
        frames_dir.mkdir(exist_ok=True)
        print(episode_file)

        with Image.open(episode_file) as gif:
            start = self.params.drop_first_n_steps + self.params.policy_selection_steps

            print("Saving first frame:")
            print(f"     timestep: {tss}/{t_tot_frames}")
            gif.seek(start + tss)
            frames = np.array(gif)[RENDER_CROP]

            print("Saving last frame:")
            print(f"     timestep: {tsl}/{t_tot_frames}")
            gif.seek(start + tsl)
            framel = np.array(gif)[RENDER_CROP]
            frames, framel = crop_to_content(frames, framel)

            if save:
                goal_id = int(trajectory.goal_id.iat[0])
                px = int(trajectory.prototype_x.iat[0])
                py = int(trajectory.prototype_y.iat[0])
                frames_file = (
                    frames_dir / f"sf_e{episode_id:02d}_g{goal_id:02d}"
                    f"_r{self.rep}_{px}{py}.png"
                )
                plt.imsave(frames_file, frames)
                framel_file = (
                    frames_dir / f"lf_e{episode_id:02d}_g{goal_id:02d}"
                    f"_r{self.rep}_{px}{py}.png"
                )
                print(framel_file)
                plt.imsave(framel_file, framel)
            return frames, framel

    def _init_labels(self, ax, trajectory, episode_id):
        """Initialize episode labels and image."""
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 2 * 9.8 + 0.5)

        self.frames, self.framel = self._get_frame_from_trajectory(episode_id, trajectory)
        tss, tsl = int(trajectory.ets.iloc[0]), int(trajectory.ets.iloc[-1])
        self.episode_templates = []
        h = 9.8 * self.frames.shape[0] / self.frames.shape[1]
        for frame, y0, name, t_ in ((self.frames, h + 0.4, "start", tss), (self.framel, 0.1, "end", tsl)):
            self.episode_templates.append(ax.imshow(frame, extent=[0.1, 9.9, y0, y0 + h], zorder=900))
            self.episode_templates.append(
                ax.add_patch(Rectangle((0.1, y0), 9.8, h, fill=False, ec="#0f8a5f" if name == "start" else "k", lw=3, zorder=950))
            )
            self.episode_templates.append(
                ax.text(0.4, y0 + h - 0.2, f"{name} (t = {t_})", fontsize=self.font_size + 1, weight="bold", va="top", zorder=1000, bbox=dict(fc="w", ec="none", alpha=0.85, pad=2))
            )

        query = self.episode_df.query(f"index=={episode_id % len(self.episode_df)}")
        objs = os.environ.get("OBJECT_LABELS", "blue cube,red triangle,green cube").split(",")
        obj = objs[query.context.iloc[0] - 1]
        stretch = query.stretch.iloc[0]
        rot = np.degrees(query.rotation.iloc[0]).round(0)

        self.episode_label = self.axes["video"].text(
            0.98,
            0.02,
            f"Object: {obj}\nStretch: {stretch}\nRotation: {rot}°",
            transform=self.axes["video"].transAxes,
            fontdict={"size": self.font_size},
            zorder=800,
            horizontalalignment="right",
            verticalalignment="bottom",
        )

        for key in ("proprio", "ssensory", "visual"):
            for lw, ec in ((4, "black"), (2, "yellow")):
                self.axes[key].add_patch(
                    Rectangle((0, 0), 1, 1, transform=self.axes[key].transAxes, fill=False, ec=ec, lw=lw, clip_on=False, zorder=1000)
                )

        self.axes["proprio"].set_title("Proprioception", pad=8)
        self.axes["ssensory"].set_title("Somatosensory", pad=8)
        self.axes["visual"].set_title("Foveal vision", pad=8)
        self.axes["proprio"].text(
            -0.3,
            -0.5,
            "Goal",
            fontdict={"size": self.font_size},
            rotation=90,
        )
        self.axes["pmap"].text(
            -1.5,
            1.5,
            "Representation grids",
            fontdict={"size": self.font_size},
            rotation=90,
        )

    def clear(self):
        """Clear all animation artists."""
        super().clear()
        for scatter in self.scatters:
            scatter.set_offsets(np.empty((0, 2)))
            scatter.set_sizes([])

    def animate(self, trajectory):
        """Create and return animation for trajectory."""
        n, polylines, alphas = self._prepare_animation_data(trajectory)
        sensor_data = trajectory.iloc[:, 6:46].to_numpy() if self.has_sensors else None

        ss_data = trajectory.loc[:, ["touch_x", "touch_y"]].to_numpy()[:, ::-1]
        p_data = trajectory.loc[:, ["proprio_x", "proprio_y"]].to_numpy()[:, ::-1]
        g_data = trajectory.loc[:, ["prototype_x", "prototype_y"]].to_numpy()[:, ::-1]

        if not self._initialized or len(self.lines1) != n:
            self._clear_artists()
            self._init_artists(n, self.episode_id, trajectory)

        offsets_pts, sizes_arr = self._prepare_sensor_data(
            n, polylines, sensor_data, trajectory
        )

        px = int(trajectory.prototype_x.iat[0])
        py = int(trajectory.prototype_y.iat[0])

        total_frames = n + self.end_steps
        self.proprio_plot.update(px, py)
        self.somato_plot.update(px, py)
        self.retina_plot.update(px, py)
        if self.online:
            tx = int(trajectory.touch_x.iloc[-1])
            ty = int(trajectory.touch_y.iloc[-1])
            ax = int(trajectory.proprio_x.iloc[-1])
            ay = int(trajectory.proprio_y.iloc[-1])
            self.vmap_plot.update(px, py, tx, ty, ax, ay)
            self.pmap_plot.update(px, py, tx, ty, ax, ay)
            self.smap_plot.update(px, py, tx, ty, ax, ay)

        def update(frame_idx):
            data_idx = min(frame_idx, n - 1)
            print(f"frame: {frame_idx:4d}")
            artists = []

            tx = int(trajectory.touch_x.iloc[data_idx])
            ty = int(trajectory.touch_y.iloc[data_idx])
            ax = int(trajectory.proprio_x.iloc[data_idx])
            ay = int(trajectory.proprio_y.iloc[data_idx])

            if not self.online:
                self.vmap_plot.update(px, py, tx, ty, ax, ay)
                self.pmap_plot.update(px, py, tx, ty, ax, ay)
                self.smap_plot.update(px, py, tx, ty, ax, ay)

            for i in range(data_idx + 1):
                arm_coords, grip_coords = polylines[i]
                age = data_idx - i
                is_start = i == 0
                visible = age <= self.trail or is_start
                alpha = 1.0 if age == 0 or is_start else float(np.clip(0.08 + 0.7 * (1 - age / self.trail), 0, 1))
                width = 3.0 if age == 0 or is_start else 1.5
                color = "#0f8a5f" if is_start else "k"
                for line, coords in ((self.lines1[i], arm_coords), (self.lines2[i], grip_coords)):
                    line.set_data(coords[:, 0], coords[:, 1]) if visible else line.set_data([], [])
                    line.set_alpha(alpha)
                    line.set_linewidth(width)
                    line.set_color(color)
                    line.set_markeredgecolor(color)
                    line.set_markerfacecolor(color)
                    line.set_zorder(-100 + n + i / n)
                artists.extend([self.lines1[i], self.lines2[i]])

                if self.has_sensors:
                    self.scatters[i].set_offsets(offsets_pts[i])
                    self.scatters[i].set_sizes(sizes_arr[i])
                    self.scatters[i].set_alpha(0.9 if age <= self.trail else 0.35)
                    artists.append(self.scatters[i])

            lo_i = max(0, data_idx - 3)
            loc_alphas = np.array([0.2, 0.4, 0.7, 1.0])[4 - (data_idx - lo_i + 1):]
            self._update_traces(data_idx, lo_i, ss_data, p_data, g_data, loc_alphas)
            self._update_reps(data_idx, lo_i, ss_data, p_data, g_data, loc_alphas)
            artists.extend([*self.reps.values(), *self._get_trace_artists()])

            tip = polylines[0][1][-1]
            self.start_text.set_position((tip[0], tip[1] + 0.15))
            self.start_text.set_text("start")
            tip = polylines[data_idx][1][-1]
            self.end_text.set_position((tip[0], tip[1] + 0.15))
            self.end_text.set_text("end" if data_idx == n - 1 else "")
            if self.has_sensors and sizes_arr[data_idx].max() > 0:
                k = int(np.argmax(sizes_arr[data_idx]))
                px_, py_ = offsets_pts[data_idx][k]
                self.touch_text.set_position((px_, py_ + 0.3))
                self.touch_text.set_text("touch")
            else:
                self.touch_text.set_text("")
            artists.extend(self.episode_templates + [self.episode_label, self.start_text, self.end_text, self.touch_text])

            self.proprio_plot.update(px, py)
            self.somato_plot.update(px, py)
            self.retina_plot.update(px, py)

            return artists

        self.anim = FuncAnimation(
            self.fig, update, frames=total_frames, interval=50, blit=True, repeat=False
        )
        return self.anim

    def _prepare_sensor_data(self, n, polylines, sensor_data, trajectory):
        """Prepare sensor offset and size data for animation."""
        offsets_pts, sizes_arr = [], []
        if self.has_sensors:
            ts_vals = trajectory.ts.to_numpy()
            indices = ts_vals.astype(int)
            all_sensors = sensor_data[indices]
            for i, (_, grip_coords) in enumerate(polylines):
                offsets_pts.append(get_sensors_coords(grip_coords))
                sizes_arr.append(np.where(all_sensors[i] > 0, 40 + 160 * all_sensors[i], 0))
        return offsets_pts, sizes_arr

    def _clear_artists(self):
        """Remove all existing artists."""
        self._remove_lines()
        for scatter in self.scatters:
            scatter.remove()
        self.scatters.clear()
        self.traces.clear()
        self.reps.clear()
        self._initialized = False

    def _update_traces(self, i, lo, ss_data, p_data, g_data, loc_alphas):
        """Draw segments among the current and three previous steps, fading with age."""
        for key, data in (("g", g_data), ("ss", ss_data), ("p", p_data)):
            for k, tr in enumerate(self.traces[key]):
                if lo <= k < i:
                    tr.set_data(*data[k : k + 2].T)
                    tr.set_linewidth(1.5 + 3 * loc_alphas[k + 1 - lo])
                    tr.set_alpha(loc_alphas[k + 1 - lo])
                else:
                    tr.set_data([], [])

    def _update_reps(self, i, lo, ss_data, p_data, g_data, loc_alphas):
        """Draw markers for the current and three previous steps, fading with age."""
        for key, data in (("g", g_data), ("ss", ss_data), ("p", p_data)):
            self.reps[key].set_offsets(data[lo : i + 1])
            self.reps[key].set_sizes(100 + 250 * loc_alphas)
            fc = np.tile(self.reps[key].get_facecolor()[:1], [len(loc_alphas), 1])
            ec = np.tile(self.reps[key].get_edgecolor()[:1], [len(loc_alphas), 1])
            fc[:, 3] = loc_alphas
            ec[:, 3] = loc_alphas
            self.reps[key].set_facecolor(fc)
            self.reps[key].set_edgecolor(ec)

    def _get_trace_artists(self):
        """Get all trace artists as flat list."""
        return [seg for trace in self.traces.values() for seg in trace]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process episode and goal identifiers.")
    parser.add_argument(
        "-e",
        "--episode_id",
        type=int,
        help="Unique identifier for the episode",
    )
    parser.add_argument(
        "-r",
        "--rep",
        type=int,
        help="Number of episode repetition",
    )
    parser.add_argument(
        "-g",
        "--goal_id",
        type=int,
        help="Unique identifier for the goal (default: the goal with most touch steps)",
    )
    parser.add_argument(
        "-t",
        "--trail",
        type=int,
        default=12,
        help="Number of past timesteps shown for arm and representation traces",
    )
    parser.add_argument(
        "-l",
        "--list",
        action="store_true",
        help="Only list the table of episodes and goals",
    )
    parser.add_argument(
        "-m",
        "--episode_matches",
        action="store_true",
        help="Only list the table of episode matches",
    )
    parser.add_argument(
        "-o",
        "--online",
        action="store_true",
        help="Render online",
    )
    parser.add_argument(
        "-f",
        "--fast",
        action="store_true",
        help="Fast rendering of representations",
    )
    parser.add_argument(
        "-d",
        "--last_frame",
        action="store_true",
        help="Only saves last frame image",
    )
    parser.add_argument(
        "-s",
        "--simplified",
        action="store_true",
        help="Simplified animation, trajectories only",
    )
    args = parser.parse_args()

    params = run_parameters()
    g = GraphManager(None, params)
    font_size = 11

    df, has_sensors, weights = load_and_process_data(trajectory_file="trajectory_df.csv")
    seeds = np.sort(df.e_seed.unique())
    wfile = "weights.npy"

    gdf = (
        df.groupby(["e_seed", "episode_id", "goal_id"])
        .first()
        .reset_index()[["e_seed", "episode_id", "goal_id"]]
    )

    if args.episode_matches:
        mdf = df
        print(mdf)
        sys.exit()

    if args.list:
        eseed_idcs = gdf.e_seed.unique()
        eseed_idcs.sort()
        eseed_map = {v: i for i, v in enumerate(eseed_idcs)}
        gdf.loc[:, "rep"] = gdf.e_seed.map(eseed_map)
        del gdf["e_seed"]

        gdf = gdf.groupby(["rep", "episode_id"]).count().reset_index()
        gdf = gdf.pivot(index="episode_id", columns="rep").reset_index()
        print(gdf.columns)
        gdf.columns = [
            "_".join(map(str, col)).strip("_") if isinstance(col, tuple) else col
            for col in gdf.columns
        ]
        gdf["type"] = [["B", "R", "G"][i] for i in np.arange(18) % 3]
        print(gdf)
        sys.exit()

    if args.goal_id is None:
        sensor_cols = [c for c in df.columns if c[0] == "s" and c[1:].isdigit()]
        if not sensor_cols:
            raise ValueError("No touch data to choose a goal from: pass --goal_id")
        sel = df[(df.e_seed == seeds[args.rep]) & (df.episode_id == args.episode_id)]
        touch_steps = (sel[sensor_cols].sum(axis=1) > 0).groupby(sel.goal_id).sum()
        args.goal_id = int(touch_steps.idxmax())
        print(f"Goal {args.goal_id} chosen: {touch_steps.max()} touch steps")

    curr_episode_gdf = gdf.query(
        f"episode_id == {args.episode_id} and e_seed == {int(seeds[args.rep])}"
    )

    curr_episode_gdf = curr_episode_gdf.copy()
    curr_episode_gdf.loc[:, "curr_goal"] = ""

    mask = curr_episode_gdf["goal_id"] == args.goal_id
    curr_episode_gdf.loc[mask, "curr_goal"] = "*"

    print()
    print(curr_episode_gdf)
    print()

    if args.goal_id not in curr_episode_gdf["goal_id"].values:
        raise ValueError("The current episode do not reach the this goal number")

    df.loc[:, "ets"] = df.groupby(["e_seed", "episode_id"]).cumcount()
    mask = df.e_seed == seeds[args.rep]
    mask &= df.episode_id == args.episode_id
    trajectories = df.loc[mask].copy()
    mask &= df.goal_id == args.goal_id
    trajectory = df.loc[mask].copy()

    if args.online:
        matplotlib.use("qtagg")
    else:
        matplotlib.use("agg")

    px = int(trajectory.prototype_x.iat[0])
    py = int(trajectory.prototype_y.iat[0])

    if args.simplified:
        xlims, ylims = np.array([-2, 4]), np.array([-3, 3])
        fig, ax = plt.subplots(1, 1, figsize=(1, 1 * (np.ptp(xlims) / np.ptp(ylims))))
        ax.set_axis_off()
        ax.set_axpect = "equal"
        animator = SimpleTrajectoryAnimator(
            fig,
            ax,
            args.episode_id,
            args.rep,
            xlims,
            ylims,
        )

    else:
        xlims, ylims = arm_limits(trajectory)
        ylims = np.array([ylims[1] - VIDEO_ASPECT * np.ptp(xlims), ylims[1]])
        fig, axes, xlims, ylims, sensor_points = create_figure_layout(g, xlims, ylims)

        setup_ax(axes, "video", xlims, ylims)

        animator = TrajectoryAnimator(
            params,
            font_size,
            axes,
            fig,
            has_sensors,
            xlims,
            ylims,
            args.episode_id,
            args.rep,
            fast=args.fast,
            trajectories=trajectories,
            weights=weights,
            sensor_points=sensor_points,
            g=g,
            wfile=wfile,
            online=args.online,
            trail=args.trail,
        )

        if args.last_frame:
            animator._get_frame_from_trajectory(args.episode_id, trajectory, save=True)
            sys.exit()

    anim = animator.animate(trajectory)

    if args.online:
        print(f"x: {px:< 2d} y: {py:< 2d}")
        animator.show()
    else:
        animator.save_animation(args.goal_id, px, py)
