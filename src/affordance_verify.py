#!/usr/bin/env python
"""Checks of the match-increment-at-event measure from saved recordings: label-shuffle null, dose-response, episode sensitivity."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, wilcoxon
from sklearn.cluster import AgglomerativeClustering

import behaviour_affordance as ba

N_PERM = 2000


def lost(table, labels, k, valid):
    """(within - between) / within of the increment at the event; table[c, i] = episode i with actions from cluster c."""
    own = np.arange(k)[:, None] == labels[None]
    within = (table * own).sum(0)[valid].mean()
    between = ((table * ~own).sum(0) / (k - 1))[valid].mean()
    return within - between, within, between


def group_gap(table, labels, group_of, had):
    k = len(group_of)
    g_ep = group_of[labels]
    mates = (group_of[:, None] == g_ep[None]) & (np.arange(k)[:, None] != labels[None])
    other = group_of[:, None] != g_ep[None]
    ok = had & mates.any(0) & other.any(0)
    m = (table * mates).sum(0) / np.maximum(mates.sum(0), 1)
    o = (table * other).sum(0) / np.maximum(other.sum(0), 1)
    return (m - o)[ok].mean(), m[ok].mean(), o[ok].mean(), int(ok.sum())


def draw(path, title, table, labels, k, had, others, donor_dist, same_cell, row):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    swap = np.full((k, k), np.nan)
    for c in range(k):
        keep = (labels == c) & had
        if keep.any():
            swap[:, c] = table[:, keep].mean(1)
    im = ax[0].imshow(swap, cmap="viridis", vmin=0)
    ax[0].plot(range(k), range(k), "s", mfc="none", mec="white", ms=14)
    ax[0].set(xlabel="movement type of the episode", ylabel="movement type of the donor", xticks=range(k), yticks=range(k),
              title="Average gain at the event")
    fig.colorbar(im, ax=ax[0], fraction=0.046, pad=0.03)
    d, v = donor_dist[others], table[others]
    pick = np.random.default_rng(0).choice(len(d), min(4000, len(d)), replace=False)
    ax[1].scatter(d[pick], v[pick], s=5, alpha=0.2, color="#2a78d6", linewidths=0)
    edges = np.quantile(d, np.linspace(0, 1, 9))
    mid = [(d >= a) & (d <= b) for a, b in zip(edges[:-1], edges[1:])]
    ax[1].plot([d[m].mean() for m in mid], [v[m].mean() for m in mid], "-o", color="#eb6834", lw=2, label="mean per bin")
    ax[1].set(xlabel="distance between the episode's arm path and the donor's", ylabel="gain at the event",
              title=f"Further donors give less gain (rho {row['dose_donor_rho']:.2f})")
    ax[1].legend(frameon=False)
    bars = [("own\nmovements", row["own_increment"], "#1baf7a"), ("same\ntype", row["within"], "#2a78d6"),
            ("other type,\nsame cell", row["other_same_cell"], "#eb6834"), ("other type,\nother cell", row["other_diff_cell"], "#9aa3b5")]
    ax[2].bar(range(4), [b[1] for b in bars], color=[b[2] for b in bars])
    ax[2].set(xticks=range(4), xticklabels=[b[0] for b in bars], ylabel="average gain at the event", title="Where the donor's movements come from")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def verify(path, seed=0, fig_path=None, title=""):
    z = dict(np.load(path))
    k, labels, n = int(z["k"]), z["labels"], len(z["labels"])
    onset = int(z["onset"])
    had = z["event_t"] >= 0
    table = np.nan_to_num(z["at_event_inc"])
    sizes = np.bincount(labels, minlength=k)
    valid = (sizes[labels] > 1) & had
    row = {"k": k, "episodes": int(valid.sum())}
    row["gap"], row["within"], row["between"] = map(float, lost(table, labels, k, valid))
    row["own_increment"] = float(z["event_inc"][valid].mean())
    row["lost"] = row["gap"] / row["own_increment"]
    row["ceiling_lost"] = float((row["own_increment"] - row["between"]) / row["own_increment"])

    rng = np.random.default_rng(seed)
    null = np.array([lost(table, rng.permutation(labels), k, valid)[0] for _ in range(N_PERM)]) / row["own_increment"]
    row.update(null_mean=float(null.mean()), null_sd=float(null.std()), perm_p=float((1 + (null >= row["lost"]).sum()) / (N_PERM + 1)))

    cell = ba.se.cell_labels(z["ctx"], z["rot0"])

    def cell_shuffle():
        out = labels.copy()
        for c in np.unique(cell):
            idx = np.where(cell == c)[0]
            out[idx] = rng.permutation(labels[idx])
        return out

    shuffles = [cell_shuffle() for _ in range(N_PERM)]
    null_c = np.array([lost(table, s, k, valid)[0] for s in shuffles]) / row["own_increment"]
    row["cellnull_kept_label"] = float(np.mean([(s == labels)[valid].mean() for s in shuffles]))
    row.update(cellnull_mean=float(null_c.mean()), cellnull_sd=float(null_c.std()),
               cellperm_p=float((1 + (null_c >= row["lost"]).sum()) / (N_PERM + 1)))

    x = ba.behaviour_features(z["joints"][:, onset - 1:])
    centre = np.stack([x[labels == c].mean(0) for c in range(k)])
    dist = np.linalg.norm(x[None] - centre[:, None], axis=-1)
    others = (np.arange(k)[:, None] != labels[None]) & valid[None]
    row["dose_rho"] = float(spearmanr(dist[others], table[others])[0])
    donor_dist = np.linalg.norm(x[None] - x[z["donors"]], axis=-1)
    row["dose_donor_rho"] = float(spearmanr(donor_dist[others], table[others])[0])
    same_cell = cell[z["donors"]] == cell[None]
    row["other_same_cell"] = float(table[others & same_cell].mean())
    row["other_diff_cell"] = float(table[others & ~same_cell].mean())
    row["same_cell_share"] = float((others & same_cell).sum() / others.sum())
    mine = (np.arange(k)[:, None] == labels[None]) & valid[None]
    for name, mask in (("sc_same_cell", mine & same_cell), ("sc_diff_cell", mine & ~same_cell),
                       ("oc_same_cell", others & same_cell), ("oc_diff_cell", others & ~same_cell)):
        row[name], row["n_" + name] = float(table[mask].mean()) if mask.any() else float("nan"), int(mask.sum())
    row["cluster_effect_same_cell"] = row["sc_same_cell"] - row["oc_same_cell"]
    row["cluster_effect_diff_cell"] = row["sc_diff_cell"] - row["oc_diff_cell"]
    row["cell_effect_other_cluster"] = row["oc_same_cell"] - row["oc_diff_cell"]
    row["cell_effect_same_cluster"] = row["sc_same_cell"] - row["sc_diff_cell"]

    dev_rot = np.abs(np.degrees(z["rot"] - z["rot0"]))
    own_cluster = np.arange(k)[:, None] == labels[None]
    means = {c: (dev_rot[(cell == c) & valid].mean(), z["event_inc"][(cell == c) & valid].mean()) for c in np.unique(cell)}
    dev_c = dev_rot - np.array([means[c][0] for c in cell])
    inc_c = z["event_inc"] - np.array([means[c][1] for c in cell])
    row["own_vs_deviation_rot"] = float(spearmanr(dev_c[valid], inc_c[valid])[0])
    odd, even = np.arange(k) % 2 == 1, np.arange(k) % 2 == 0
    a = (table * (~own_cluster) * odd[:, None]).sum(0) / np.maximum(((~own_cluster) * odd[:, None]).sum(0), 1)
    b = (table * (~own_cluster) * even[:, None]).sum(0) / np.maximum(((~own_cluster) * even[:, None]).sum(0), 1)
    both = valid & ((~own_cluster) * odd[:, None]).any(0) & ((~own_cluster) * even[:, None]).any(0)
    row["between_halves_r"] = float(np.corrcoef(a[both], b[both])[0, 1])

    counts = np.stack([np.bincount(cell[labels == c], minlength=cell.max() + 1) for c in range(k)])
    profile = counts / counts.sum(1, keepdims=True)
    group_of = AgglomerativeClustering(n_clusters=max(2, round(k / 3)), linkage="average").fit_predict(profile)
    row["groups"] = int(len(np.unique(group_of)))
    gap_g, mates, other, n_ok = group_gap(table, labels, group_of, had)
    own = row["own_increment"]
    row.update(group_gap=float(gap_g / own), group_mates=float(mates / own), group_other=float(other / own), group_episodes=n_ok)
    null_g = np.array([group_gap(table, labels, rng.permutation(group_of), had)[0] for _ in range(N_PERM)]) / own
    null_g = null_g[~np.isnan(null_g)]
    row.update(group_null_mean=float(null_g.mean()), group_null_sd=float(null_g.std()),
               group_p=float((1 + (null_g >= row["group_gap"]).sum()) / (len(null_g) + 1)))

    def share(idx):
        return lost(table[:, idx], labels[idx], k, valid[idx])[0] / z["event_inc"][idx][valid[idx]].mean()

    row["boot_sd"] = float(np.std([share(rng.integers(0, n, n)) for _ in range(300)]))
    halves = [rng.permutation(n) for _ in range(100)]
    row["half_diff"] = float(np.mean([abs(share(h[: n // 2]) - share(h[n // 2:])) for h in halves]))
    if fig_path:
        draw(fig_path, title, table, labels, k, had, others, donor_dist, same_cell, row)
    return row


def clean(x):
    # an undefined value (e.g. a correlation over constant data) is written as null: NaN is not valid JSON and breaks the page
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return None if isinstance(x, float) and not np.isfinite(x) else x


def summarise(rows):
    out = {}
    for key in rows[0]:
        v = np.array([r[key] for r in rows], float)
        v = v[np.isfinite(v)]
        out[key] = [float(v.mean()) if len(v) else None, float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None]
    lostv, nullv = [r["lost"] for r in rows], [r["null_mean"] for r in rows]
    out["wilcoxon_lost_vs_null"] = float(wilcoxon(lostv, nullv)[1])
    out["seeds_perm_p_below_.05"] = int(sum(r["perm_p"] < .05 for r in rows))
    out["seeds_group_p_below_.05"] = int(sum(r["group_p"] < .05 for r in rows))
    out["seeds_cellperm_p_below_.05"] = int(sum(r["cellperm_p"] < .05 for r in rows))
    out["seeds_dose_donor_negative"] = int(sum(r["dose_donor_rho"] < 0 for r in rows))
    out["seeds_dose_negative"] = int(sum(r["dose_rho"] < 0 for r in rows))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", required=True, help="Folder with aff_<seed>.npz from behaviour_affordance.py record")
    p.add_argument("--entry", help="entry.json of the sweep (from affordance_page.py): adds its event section and figures")
    a = p.parse_args()
    paths = sorted(Path(a.dir).glob("aff_*.npz"))
    seeds = [int(p.stem.split("_")[1]) for p in paths]
    entry = json.loads(Path(a.entry).read_text()) if a.entry else None
    figs = {f"s{s}": f"f/{entry['id']}_ev_s{s}.png" for s in seeds} if entry else {}
    rows = [verify(path, fig_path=Path(a.entry).parent / figs[f"s{s}"] if entry else None,
                   title=f"{entry['name']}, seed {s}" if entry else "") for path, s in zip(paths, seeds)]
    result = {"seeds": seeds, "per_seed": rows, "summary": summarise(rows)}
    Path(a.dir, "verify.json").write_text(json.dumps(clean(result), indent=1, allow_nan=False))
    if entry:
        entry["event"] = dict(summary=result["summary"], per_seed=[dict(seed=s, **r) for s, r in zip(seeds, rows)], figs=figs)
        Path(a.entry).write_text(json.dumps(clean(entry), allow_nan=False))
    for key, value in result["summary"].items():
        print(f"{key:<28}", value if not isinstance(value, list) else f"{value[0]:8.3f} +- {value[1]:.3f}")


if __name__ == "__main__":
    main()
