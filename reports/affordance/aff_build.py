import json

import numpy as np

D = "/home/fmannella/.claude/jobs/b0bd5f9b/tmp/affpage"
S = {n: json.load(open(f"{D}/sum_{n}.json")) for n in ("min", "knorm")}
seeds = [str(s) for s in range(100, 110)]
val = lambda n, k: [S[n][s][k] for s in seeds]


def dots(title, key, lo, hi, step, note="", stat=np.mean):
    W, H, L, T, B = 300, 230, 40, 12, 34
    y = lambda v: T + (hi - max(lo, min(hi, v))) / (hi - lo) * (H - T - B)
    out = [f'<figure class="chart"><figcaption>{title}</figcaption><svg viewBox="0 0 {W} {H}" role="img" aria-label="{title}, per seed">']
    for v in np.arange(lo, hi + 1e-9, step):
        cls = "zero" if abs(v) < 1e-9 else "grid"
        out.append(f'<line class="{cls}" x1="{L}" x2="{W - 6}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text x="{L - 6}" y="{y(v) + 3:.1f}" text-anchor="end">{v:.1f}</text>')
    xs = {"min": L + 70, "knorm": L + 190}
    for s in seeds:
        out.append(f'<line class="pair" x1="{xs["min"]}" y1="{y(S["min"][s][key]):.1f}" x2="{xs["knorm"]}" y2="{y(S["knorm"][s][key]):.1f}"/>')
    for n, x in xs.items():
        for s in seeds:
            v = S[n][s][key]
            clip = " (off scale)" if v < lo or v > hi else ""
            out.append(f'<circle class="{n}" cx="{x}" cy="{y(v):.1f}" r="4"><title>seed {s}: {v:.2f}{clip}</title></circle>')
        med = float(stat(val(n, key)))
        side = -1 if n == "min" else 1
        out.append(f'<line class="med {n}" x1="{x + side * 8}" x2="{x + side * 30}" y1="{y(med):.1f}" y2="{y(med):.1f}"/>'
                   f'<text class="v" x="{x + side * 34}" y="{y(med) + 4:.1f}" text-anchor="{"end" if side < 0 else "start"}">{med:.2f}</text>')
        out.append(f'<text x="{x}" y="{H - 12}" text-anchor="middle">{"MIN" if n == "min" else "knorm2sigma3"}</text>')
    out.append("</svg>" + (f"<p>{note}</p>" if note else "") + "</figure>")
    return "".join(out)


def allk():
    W, H, L, T, B = 520, 270, 40, 12, 38
    x = lambda k: L + (k - 3) / 9 * (W - L - 12)
    y = lambda v: T + (0.9 - v) / 0.5 * (H - T - B)
    out = [f'<figure class="chart wide"><figcaption>Prediction score at every number of clusters (mean of 10 seeds)</figcaption><div class="scroll"><svg viewBox="0 0 {W} {H}" style="min-width:520px" role="img" aria-label="Score against number of clusters">']
    for v in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        out.append(f'<line class="grid" x1="{L}" x2="{x(12)}" y1="{y(v):.1f}" y2="{y(v):.1f}"/><text x="{L - 6}" y="{y(v) + 3:.1f}" text-anchor="end">{v:.1f}</text>')
    for k in range(3, 13):
        out.append(f'<text x="{x(k):.1f}" y="{H - 22}" text-anchor="middle">{k}</text>')
    out.append(f'<text x="{(L + x(12)) / 2:.1f}" y="{H - 5}" text-anchor="middle">number of behaviour clusters</text>')
    for n, name in (("min", "MIN"), ("knorm", "knorm2sigma3")):
        for key, label, dash in (("allk_before", "image", ""), ("allk_cell", "cells", "5 4")):
            m = np.mean(val(n, key), 0)
            pts = " ".join(f"{x(k):.1f},{y(v):.1f}" for k, v in zip(range(3, 13), m))
            out.append(f'<polyline class="{n}" points="{pts}" stroke-dasharray="{dash}"><title>{name}, {label}</title></polyline>')
    out.append('</svg></div><p><span style="color:var(--min)">MIN</span> and <span style="color:var(--knorm)">knorm2sigma3</span>. Solid: image before action. Dashed: the 9 cells.</p></figure>')
    return "".join(out)


def table(head, rows):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


per_seed = table(["seed", "clusters<br>MIN / knorm", "image before action", "9 cells", "touch lost", "peak match lost"],
                 [[s, f'{S["min"][s]["k"]} / {S["knorm"][s]["k"]}'] +
                  [f'{S["min"][s][k]:.2f} / {S["knorm"][s][k]:.2f}' for k in ("info_before", "info_cell", "touch_cost_norm", "max_match_cost_norm")]
                  for s in seeds])

HEAD = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Behaviour-first affordance measure</title>
<meta name="claude:search" content="Research report on a measure of affordance use that starts from clusters of arm posture trajectories. Compares two training runs, MIN and knorm2sigma3, with per-seed dot plots, tables and a figure of the behaviour clusters for each seed. Also called the replay or counterfactual affordance analysis.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Serif:wght@600&display=swap" rel="stylesheet">
<style>
/* single reading column; charts in a wrapping row */
:root{--bg:#f7f8f9;--panel:#ffffff;--ink:#17212b;--mute:#586574;--line:#d9dee4;--min:#2563a8;--knorm:#b85c00;--display:"IBM Plex Serif",Georgia,serif;--body:"IBM Plex Sans",system-ui,sans-serif}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#12171d;--panel:#1a212a;--ink:#e6ebf0;--mute:#9aa7b5;--line:#2d3743;--min:#6aa9ea;--knorm:#f0a04b}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#12171d;--panel:#1a212a;--ink:#e6ebf0;--mute:#9aa7b5;--line:#2d3743;--min:#6aa9ea;--knorm:#f0a04b}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 var(--body)}
main{max-width:900px;margin:0 auto;padding:32px 18px 64px}
h1,h2,h3{font-family:var(--display);text-wrap:balance;line-height:1.25}
h1{font-size:30px;margin:0 0 8px}h2{font-size:21px;margin:44px 0 10px;border-top:1px solid var(--line);padding-top:22px}h3{font-size:17px;margin:24px 0 6px}
p,li{max-width:68ch}.sub{color:var(--mute);margin-top:0}
.scroll{overflow-x:auto}
table{border-collapse:collapse;margin:12px 0;font-size:14.5px;font-variant-numeric:tabular-nums;background:var(--panel)}
th,td{border:1px solid var(--line);padding:6px 11px;text-align:right}th:first-child,td:first-child{text-align:left}
.charts{display:flex;flex-wrap:wrap;gap:14px}
.chart{margin:0;flex:1 1 260px;min-width:0;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:12px}
.chart.wide{margin-top:16px}
.chart figcaption{font-weight:600;font-size:14.5px;margin-bottom:6px}.chart p{font-size:13.5px;color:var(--mute);margin:6px 0 0}
svg{width:100%;height:auto;display:block}svg text{fill:var(--mute);font:11px var(--body)}svg text.v{fill:var(--ink)}
.grid{stroke:var(--line);stroke-width:1}.zero{stroke:var(--mute);stroke-width:1}.pair{stroke:var(--line);stroke-width:1}
circle.min{fill:var(--min)}circle.knorm{fill:var(--knorm)}
polyline{fill:none;stroke-width:2}polyline.min,line.med.min{stroke:var(--min)}polyline.knorm,line.med.knorm{stroke:var(--knorm)}line.med{stroke-width:3}
.shot{background:#fff;border:1px solid var(--line);border-radius:6px;padding:6px}.shot img{max-width:100%;display:block;margin:0 auto}
.controls{display:flex;flex-wrap:wrap;gap:14px;margin:10px 0}select{font:15px var(--body);padding:5px 8px;background:var(--panel);color:var(--ink);border:1px solid var(--line);border-radius:5px}
select:focus-visible{outline:2px solid var(--min)}
</style></head><body><main>
"""

BODY = f"""
<h1>Behaviour-first affordance measure</h1>
<p class="sub">MIN against knorm2sigma3. 10 seeds (100-109), epoch 1499, 360 test episodes with small random changes of rotation and stretch. 11 December 2026.</p>

<h2>What came out</h2>
<ul>
<li><b>Behaviour follows differences inside a context.</b> The exact size, rotation and stretch predict the behaviour cluster better than the 9 size x rotation cells do, in both runs.</li>
<li><b>Much more so in knorm2sigma3.</b> The image seen before acting almost fully determines the cluster there (0.96, against 0.68 in MIN).</li>
<li><b>Replay does not separate the two runs for touch.</b> Taking a movement from the wrong cluster loses the same share of touch similarity in both (0.20 and 0.21).</li>
<li><b>This does not yet show grounding.</b> Untrained or yoked policies could also be predictable from the image, and neither was run as a baseline.</li>
</ul>

<h2>The measure</h2>
<p>The earlier measures (CTI, mutual information) take the size x rotation contexts as the categories. One context may allow several ways of acting, and two contexts may share one. This measure starts from what the arm does.</p>
<ol>
<li><b>Cluster behaviour.</b> The 5 joint angles over steps 50-199 of each episode, standardised, reduced to 10 principal components and grouped with k-means. The number of clusters is chosen per seed by the best silhouette between 3 and 12.</li>
<li><b>Ask what the clusters follow.</b> A cross-validated predictor guesses the cluster from a given input. The score is the share of the cluster uncertainty it removes, above a shuffled-label null: 0 is nothing, 1 is fully determined.</li>
<li><b>Swap movements.</b> From step 50, drive the arm with the motor commands recorded in another episode, from the same cluster or from another one. Nothing reacts to the object.</li>
</ol>

<h2>What the behaviour follows</h2>
{table(["cluster predicted from", "predictor", "MIN", "knorm2sigma3"], [
    ["the 9 size x rotation cells", "linear", "0.59", "0.54"],
    ["cells with rotation and stretch terms per cell", "linear", "0.54", "0.53"],
    ["image, posture and gaze before action", "linear", "0.55", "0.79"],
    ["exact size, rotation and stretch", "nearest neighbours", "0.73", "0.86"],
    ["image before action", "nearest neighbours", "0.68", "<b>0.96</b>"],
    ["eye position only", "linear", "0.09", "0.16"],
    ["arm posture before action", "linear", "0.00", "0.00"]])}
<p>The linear predictor understates object effects: they only appear with nearest neighbours. Gaze alone explains little, and the starting posture is the same in every episode. The nearest-neighbour rows were added after the first results were seen.</p>
<div class="charts">
{dots("Image, posture and gaze before action (linear)", "info_before", 0, 1, 0.2, "knorm2sigma3 is higher in 10 of 10 seeds, p = 0.002. Bar: mean.")}
{dots("The 9 cells (linear)", "info_cell", 0, 1, 0.2, "No difference, p = 0.13. Bar: mean.")}
</div>
{allk()}

<h2>Swapping movements between clusters</h2>
<h3>Touch lost</h3>
<p>Each episode gets a touch profile: the share of time each of 40 sensors is in contact, in 10 time blocks. <i>Touch kept</i> is 1 minus the distance from the episode's own profile, divided by the typical distance between two unrelated episodes. <i>Touch lost</i> is touch kept with a same-cluster movement minus touch kept with another-cluster movement.</p>
<h3>Peak match lost</h3>
<p>Match is the agent's own signal of how close touch and proprioception are to its goal on the 10 x 10 map. The peak is taken against the episode's original goal, until the original run first switched policy. <i>Peak match lost</i> is (same-cluster peak minus other-cluster peak) divided by the same-cluster peak.</p>
{table(["", "MIN", "knorm2sigma3", "p"], [
    ["touch kept, same-cluster movement", "0.17", "0.25", "0.03"],
    ["touch kept, other-cluster movement", "-0.04", "0.04", "0.63"],
    ["<b>touch lost</b>", "0.20", "0.21", "0.85"],
    ["peak match, same-cluster movement", "0.23", "0.29", "0.01"],
    ["peak match, other-cluster movement", "0.21", "0.19", "0.43"],
    ["<b>peak match lost</b>, median seed", "0.15", "0.31", ""],
    ["<b>peak match lost</b>, mean", "-0.02", "0.32", "0.06"]])}
<div class="charts">
{dots("Touch lost", "touch_cost_norm", -0.2, 1, 0.2, "Bar: mean.")}
{dots("Peak match lost", "max_match_cost_norm", -0.4, 0.8, 0.2, "MIN seed 107, the run that failed to learn, is at -1.49, below the plotted range. Bar: median.", stat=np.median)}
</div>
<p>Even a movement from the same cluster keeps only 17-25% of the touch similarity, so replaying without reacting destroys most of it. Before normalising, touch lost looked larger in knorm2sigma3 (0.57 against 0.26); that was a difference of scale.</p>

<h2>The clusters</h2>
<p>Each panel shows the mean joint angles of one cluster and, below, how many of its episodes come from each size and rotation (40 episodes per combination). Clusters are ordered by size.</p>
<div class="controls"><label>Run <select id="run"><option value="min">MIN</option><option value="knorm">knorm2sigma3</option></select></label>
<label>Seed <select id="seed">{"".join(f"<option>{s}</option>" for s in seeds)}</select></label></div>
<div class="shot"><img id="shot" src="f/min_100.png" alt="Behaviour clusters, MIN, seed 100"></div>

<h2>Per seed</h2>
<p>Each pair is MIN / knorm2sigma3.</p>
{per_seed}

<h2>Limits</h2>
<ul>
<li>No untrained or yoked baseline, so high predictability may come from input-driven selection alone.</li>
<li>The number of clusters differs between runs and seeds (mean 4.8 in MIN, 7.4 in knorm2sigma3). Replay results rise with it; the prediction scores hold at every number.</li>
<li>About 28 measures were compared. Only the before-action prediction is solid; values near p = 0.05 are fragile.</li>
<li>MIN is the earlier run whose evaluation has the shared-controller bug, and it was evaluated with its own code. In both runs, replaying an episode's own commands reproduced it exactly.</li>
<li>Neither replay measure says whether the object was grasped.</li>
</ul>
<p class="sub">p values are paired Wilcoxon tests across the 10 seeds. Code: <code>src/behaviour_affordance.py</code>, branch grasp3t, commit a5860fa.</p>
</main>
<script>
const run = document.getElementById("run"), seed = document.getElementById("seed"), shot = document.getElementById("shot");
function show() {{
  shot.src = "f/" + run.value + "_" + seed.value + ".png";
  shot.alt = "Behaviour clusters, " + run.selectedOptions[0].text + ", seed " + seed.value;
}}
run.addEventListener("change", show);
seed.addEventListener("change", show);
</script></body></html>
"""

open(f"{D}/index.html", "w").write(HEAD + BODY)
