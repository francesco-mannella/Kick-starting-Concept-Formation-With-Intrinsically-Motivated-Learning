#!/usr/bin/env python
import argparse
import sqlite3
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e5e4e0"
COLORS = {"agent": "#2a78d6", "parasite": "#eb6834", "former parasite": "#1baf7a"}

WEIGHTED_LOST = "eval_gain_lost_weighted"

PANELS = [
    ("Internal alignment", "grid_comp_mean", None),
    ("Success rate", "eval_episode_success_rate", (0, 1)),
    ("Success above a null policy: own minus\nwith used prototypes shuffled", "eval_success_above_null", None),
    ("Fraction of the gain lost with another type\n× fraction of episodes with an event", WEIGHTED_LOST, None),
]

GAIN_PANELS = {
    8: [[("Movement types: effective number\nof the 8 types, exp(entropy)", "eval_movement_types", None),
         ("Movement size (rad): summed rotation\nof the 5 joints per episode", "eval_movement_size", None)]],
}

FIGURES = {
    5: [("agent", "parasite", "")],
    6: [("agent", "parasite", ""), ("parasite", "parasite", "_par")],
    7: [("agent", "parasite", ""), ("parasite", "parasite", "_par"), ("former parasite", "former", "")],
    8: [("agent", "parasite", ""), ("parasite", "parasite", "_par"), ("former parasite", "former", "")],
    "6_noagent": [("parasite", "parasite", "_par")],
    "7_all": [("agent", "parasite", ""), ("parasite", "parasite", "_par"),
              ("former parasite", "former", "")],
    "7_noagent": [("former parasite", "former", "")],
}


def wide_table(con, group, key):
    df = pd.read_sql(
        "SELECT r.name, m.step, m.value FROM metrics m JOIN runs r ON r.id = m.run_id"
        " WHERE r.grp = ? AND m.key = ?",
        con,
        params=(group, key),
    )
    df["seed"] = df["name"].str[-3:].astype(int)
    return df.pivot(index="step", columns="seed", values="value")


def series(con, group, key):
    if key.startswith(WEIGHTED_LOST):
        # a seed without events has no gain to lose: it scores 0 instead of being left out
        suffix = key[len(WEIGHTED_LOST):]
        events = wide_table(con, group, "eval_gain_events" + suffix)
        wide = wide_table(con, group, "eval_gain_lost" + suffix).reindex_like(events).fillna(0) * events
    else:
        wide = wide_table(con, group, key)
    if wide.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float), 0
    return wide.mean(axis=1), wide.std(axis=1), wide.shape[1]


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)


def panel_rows(number):
    if number in GAIN_PANELS:
        return GAIN_PANELS[number]
    return [PANELS]


def has_data(con, number):
    keys = [key for row in panel_rows(number) for _, key, _ in row]
    count = con.execute(f"SELECT COUNT(*) FROM metrics WHERE key IN ({','.join('?' * len(keys))})", keys).fetchone()[0]
    return count > 0


def panel_tops(con):
    tops = {}
    for _, key, _ in PANELS:
        for number, series_list in FIGURES.items():
            if number in GAIN_PANELS:
                continue
            for _, group, suffix in series_list:
                mean, sd, _ = series(con, group, key + suffix)
                tops[key] = max(tops.get(key, 0), (mean + sd).max())
    return tops


def make_figure(con, number, out_dir, table, tops):
    rows = panel_rows(number)
    columns = len(rows[0])
    fig, axes = plt.subplots(len(rows), columns, figsize=(max(4 * columns, 8), 3.8 * len(rows)), facecolor=SURFACE, squeeze=False)
    handles, nseeds, xmax = {}, {}, [1]
    for ax, (title, key, ylim) in zip(axes.ravel(), [p for row in rows for p in row]):
        style(ax)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Epoch", color=INK2, fontsize=9)
        local, low = 0, 0
        for label, group, suffix in FIGURES[number]:
            name = "parasite" if suffix else label
            mean, sd, n = series(con, group, key + suffix)
            if mean.empty:
                ax.text(0.5, 0.5, "not logged in these runs", transform=ax.transAxes, ha="center", color=INK2, fontsize=9)
                continue
            nseeds[name] = min(nseeds.get(name, n), n)
            local = max(local, (mean + sd.fillna(0)).max())
            low = min(low, (mean - sd.fillna(0)).min())
            xmax[0] = max(xmax[0], mean.index.max())
            color = COLORS[name]
            ax.fill_between(mean.index, mean - sd, mean + sd, color=color, alpha=0.16,
                            linewidth=0)
            (line,) = ax.plot(mean.index, mean, color=color, linewidth=1.8, label=name,
                              marker="o" if len(mean) < 20 else None, markersize=3)
            handles[name] = line
            for step, m, s in zip(mean.index, mean, sd):
                table.append((number, title.replace("\n", " "), name, step, m, s, n))
        ax.set_xlim(0, xmax[0] if number in GAIN_PANELS else 1500)
        if ylim:
            ax.set_ylim(*ylim)
        else:
            ax.set_ylim(low * 1.02, (tops.get(key) or local or 1) * 1.02)
    fig.legend(handles.values(), handles.keys(), loc="upper right", ncol=len(handles),
               frameon=False, labelcolor=INK, fontsize=10, bbox_to_anchor=(0.995, 1 + 0.02 / len(rows)))
    counts = set(nseeds.values())
    note = f"{counts.pop()} replications" if len(counts) == 1 else \
        "replications (fewest in any panel): " + ", ".join(f"{name} {n}" for name, n in nseeds.items())
    if any(key == WEIGHTED_LOST for row in rows for _, key, _ in row):
        note += "; a seed without events scores 0 in the gain lost"
    fig.text(0.005, 0.01, f"Mean and standard deviation over {note}.", color=INK2, fontsize=8)
    top = 0.08 if any("\n" in title for row in rows for title, _, _ in row) else 0.03
    fig.tight_layout(rect=(0, 0.04 / len(rows), 1, 1 - top / len(rows)))
    path = out_dir / f"fig{number}.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return path


def parse_arguments():
    parser = argparse.ArgumentParser(description="Plot Figs 5-7 from the local database")
    parser.add_argument("--db", required=True)
    parser.add_argument("--out", default="figures")
    parser.add_argument("--only", nargs="+", default=None, help="Figures to draw, e.g. --only 8 (default: all)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(args.db)
    table = []
    tops = panel_tops(con)
    groups = {g for (g,) in con.execute("SELECT DISTINCT grp FROM runs")}
    if "agent" in groups and not groups & {"parasite", "former"}:
        FIGURES[7] = FIGURES[8] = [("agent", "agent", "")]
    for number in GAIN_PANELS:
        key = "eval_movement_size"
        FIGURES[number] = [(name, group, suffix) for name, group, suffix in FIGURES[number]
                           if con.execute("SELECT COUNT(*) FROM metrics m JOIN runs r ON r.id = m.run_id WHERE r.grp = ? AND m.key = ?",
                                          (group, key + suffix)).fetchone()[0]] or FIGURES[number]
    for number in FIGURES:
        if args.only and str(number) not in args.only:
            continue
        if number in GAIN_PANELS and not has_data(con, number):
            print(f"fig{number} skipped: no eval_gain_* metrics in the database (run gain_offline.py)")
            continue
        print(make_figure(con, number, out_dir, table, tops))
    columns = ["figure", "panel", "series", "epoch", "mean", "sd", "replications"]
    pd.DataFrame(table, columns=columns).to_csv(out_dir / "fig567_table.csv", index=False)
    print(out_dir / "fig567_table.csv")
