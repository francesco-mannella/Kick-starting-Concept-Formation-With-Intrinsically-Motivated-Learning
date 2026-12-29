"""Every value quoted in the paper that comes from the tables of the pipeline; run after all the steps."""
import json, sqlite3
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from config import AN, OUT, SEEDS, SWEEP

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
LAST, TOP = 1499, 10
upto = lambda *e: [*e, LAST]


def head(t): print(f"\n===== {t}")


def test(nm, x, y):
    d = pd.concat([x, y], axis=1).dropna(); a, b = d.iloc[:, 0], d.iloc[:, 1]
    p = wilcoxon(a, b).pvalue if (a != b).any() else 1
    print(f"{nm:62s} {a.mean():.3f} vs {b.mean():.3f}  higher {(a > b).sum()} lower {(a < b).sum()} of {len(d)}  p={p:.5f}")


con = sqlite3.connect(f"file:{SWEEP}/runs.db?mode=ro", uri=True)
db = pd.read_sql("select r.name, m.step, m.key, m.value from metrics m join runs r on r.id=m.run_id where m.key like 'eval%'", con)
db["seed"] = db.name.str[-3:].astype(int); db = db[db.seed.isin(SEEDS)]
WHO = {"agent": ("parasite", ""), "parasite": ("parasite", "_par"), "former": ("former", "")}


def metric(who, key):
    g, suf = WHO[who]
    d = db[db.name.str.startswith(g) & (db.key == key + suf)]
    return d.pivot(index="step", columns="seed", values="value").sort_index()


head("success rate and success above a null policy: mean (sd)")
for key in ("eval_episode_success_rate", "eval_success_above_null"):
    for who in WHO:
        t = metric(who, key)
        print(key, who, {int(e): f"{t.loc[e].mean():.3f} ({t.loc[e].std():.3f}, n={t.loc[e].count()})" for e in t.index if e in (0, 50, 100, 150, 200, 250, 350, 500, 1000, LAST)})
S = {w: metric(w, "eval_episode_success_rate") for w in WHO}
Z = {w: metric(w, "eval_success_above_null") for w in WHO}
for e in upto(50, 100, 200, 250):
    test(f"success agent > former, epoch {e}", S["agent"].loc[e], S["former"].loc[e])
    if e in Z["former"].index: test(f"above null agent > former, epoch {e}", Z["agent"].loc[e], Z["former"].loc[e])

head("alignment recomputed from the predictor: mean (sd)")
b = pd.read_csv(OUT / "tables/fig_bump.csv")
r = b.pivot_table(index=["cond", "epoch"], columns="seed", values="rho")
for c in ("agent", "parasite", "former"):
    m = r.loc[c]; print(c, {int(e): f"{m.loc[e].mean():.3f} ({m.loc[e].std():.3f})" for e in m.index if e in (0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 1000, LAST)})
f = r.loc["former"]; m = f.mean(axis=1); lo = m.idxmin()
print(f"former lowest mean {m.min():.3f} at epoch {lo}; single replications at that epoch {f.loc[lo].min():.2f}-{f.loc[lo].max():.2f}, lowest of each {f.min().min():.2f}-{f.min().max():.2f}")
b["goal"] = (b.touch + b.proprio) / 2; b["goal0"] = (b.touch_null + b.proprio_null) / 2
print(b.groupby(["cond", "epoch"])[["goal", "goal0"]].mean().loc["former"].round(2).T.to_string())
for o in ("parasite", "former"): test(f"alignment agent > {o}, epoch {LAST}", r.loc["agent"].loc[LAST], r.loc[o].loc[LAST])

head("events lost with another movement")
v = pd.read_csv(OUT / "fig6/events_lost_per_seed.csv"); v["dep"] = (v.e_own * v.lost_restricted).fillna(0)
print(v.groupby(["condition", "epoch"])[["e_own", "e_same_restricted", "e_other_restricted", "lost_restricted", "dep"]].mean().round(3).to_string())
D = v.pivot_table(index=["condition", "epoch"], columns="seed", values="dep"); L = v.pivot_table(index=["condition", "epoch"], columns="seed", values="lost_restricted")
print("sd at the last epoch", D.xs(LAST, level="epoch").std(axis=1).round(3).to_dict())
print("replications without events", v[v.e_own == 0].groupby(["condition", "epoch"]).size().to_dict())
for e in sorted(v.epoch.unique()):
    if e: test(f"events lost agent > former, epoch {e}", D.loc["agent", e], D.loc["former parasite", e])
test("events lost agent > parasite, last", D.loc["agent", LAST], D.loc["parasite", LAST])

head("early learning and reset arms")
p = pd.read_csv(OUT / "tables/reset_gfb_per_seed.csv").set_index("seed")
never = 10 ** 6
print(p.groupby("arm")[["success", "contact"]].mean().round(3).to_string())
print("median epochs to 0.8 within 500:", p.fillna({"epochs_to_08": never}).groupby("arm").epochs_to_08.median().to_dict(), "not reached:", p[p.epochs_to_08.isna()].groupby("arm").size().to_dict())
q = {k: {int(s): x for s, x in d["reached"].items()} for k, d in json.loads((OUT / "fig9/fig9_data.json").read_text()).items()}
for k, d in q.items(): print(k, "median", np.median([never if x is None else x for x in d.values()]), "never", sum(x is None for x in d.values()))
for a in ("comp", "pol", "polcomp", "sens", "former"):
    for c in ("success", "contact"):
        for o in ("agent", "former"):
            if a != o: test(f"{c} {a} vs {o}", p[p.arm == a][c], p[p.arm == o][c])

head("control over the object")
c = pd.read_csv(OUT / "emp/touch_CG.csv"); V = ["C9", "G9", "C6", "G6"]
print(c[c.epoch.isin([10, 50, 100, 250, 500, LAST])].groupby(["who", "epoch"])[["HE"] + sum([[x, x + "0"] for x in V], [])].mean().round(3).to_string())
by = lambda who, e: c[(c.who == who) & (c.epoch == e)].set_index("seed")
for who in ("agent", "parasite"):
    for x in V:
        z = lambda e: by(who, e)[x] - by(who, e)[x + "0"]
        test(f"{who} {x} against shuffled, {LAST}", by(who, LAST)[x], by(who, LAST)[x + "0"])
        for e0, e1 in ((10, 50), (50, 250), (50, LAST), (250, LAST)):
            if e0 != e1: test(f"{who} {x} above shuffled {e1} > {e0}", z(e1), z(e0))
for x in V: test(f"agent > parasite {x} above shuffled, {LAST}", by("agent", LAST)[x] - by("agent", LAST)[x + "0"], by("parasite", LAST)[x] - by("parasite", LAST)[x + "0"])
for x, y in (("C9", "G9"), ("C6", "G6")): test(f"agent {x} against {y}, {LAST}", by("agent", LAST)[x], by("agent", LAST)[y])
t = pd.read_csv(OUT / "emp/touch_E_epochs.csv")
print(t[t.E.isin(["map_first", "raw_first"])].groupby(["E", "who", "epoch"])[["HE", "C", "C0", "G", "G0"]].mean().round(3).to_string())
for E in ("map_first", "raw_first"):
    at = lambda who, e: t[(t.E == E) & (t.who == who) & (t.epoch == e)].set_index("seed")
    for x in "CG":
        above = lambda who, e: at(who, e)[x] - at(who, e)[x + "0"]
        for who in ("agent", "parasite"):
            test(f"{E} {who} {x} against shuffled, {LAST}", at(who, LAST)[x], at(who, LAST)[x + "0"])
            for e0, e1 in ((10, 50), (50, LAST)): test(f"{E} {who} {x} above shuffled {e1} > {e0}", above(who, e1), above(who, e0))
        for e in sorted(t.epoch.unique()): test(f"{E} agent > parasite {x} above shuffled, {e}", above("agent", e), above("parasite", e))
        test(f"{E} agent > parasite {x} above shuffled / H(E), {LAST}", above("agent", LAST) / at("agent", LAST).HE, above("parasite", LAST) / at("parasite", LAST).HE)
    test(f"{E} agent C against G, {LAST}", at("agent", LAST).C, at("agent", LAST).G)
touch = {"parasite": np.mean([(np.load(AN / f"emp/first_goal_par/free_{s}_{LAST:06d}.npz")["e_free"] > 0).mean() for s in SEEDS]),
         "agent": np.mean([(np.load(AN / f"emp/first_goal_agent/free_{s}_{LAST:06d}.npz")["e_free"] > 0).mean() for s in SEEDS])}
print("fraction of episodes with contact", {k: round(float(x), 3) for k, x in touch.items()})

head("correspondence between visual groups and goal regions")
m = pd.read_csv(OUT / "tables/cg_match.csv"); print(m.groupby(["who", "epoch"])[["ari", "rotated", "other"]].mean().round(3).to_string())
for who in ("agent", "parasite"):
    y = lambda e, k: m[(m.who == who) & (m.epoch == e)].set_index("seed")[k]
    for e in upto(50, 250):
        for k in ("rotated", "other"): test(f"{who} same replication > {k}, {e}", y(e, "ari"), y(e, k))
    test(f"{who} same replication {LAST} > 50", y(LAST, "ari"), y(50, "ari"))

head("variance between the policies")
m = pd.read_csv(OUT / "tables/policy_variance.csv").set_index("seed")
for k in ("weights", "final_position", "joints_test"): test(f"{k} agent > parasite, {LAST}", m[m.who == "agent"][k], m[m.who == "parasite"][k])

head("goals imposed on the same object")
G = pd.concat([pd.read_csv(AN / f"goals/res/{e:06d}_{TOP}_95.csv") for e in upto(50, 100, 250, 500)]).merge(pd.read_csv(AN / "goals/res/goals_per_object.csv"), on=["epoch", "group", "seed"], validate="1:1")
g = lambda gr, e, k: G[(G.group == gr) & (G.epoch == e)].set_index("seed")[k]
print(G.groupby(["group", "epoch"])[["specific_m_own", "specific1_own", "specific_m_other_used", "specific1_other_used", "flex_copies_used", "flex1_copies_used", "flex0_copies_used", "flex_copies_all", "flex0_copies_all", "flex_pairs_used", "flex1_pairs_used", "goals_per_object", "objects_per_goal", "objects_per_goal0", "objects_with_more_goals", "used", "goals_on_object", "goals_on_object0", "goals_on_object_all", "select_specific", "select0_specific"]].mean().round(3).T.to_string())
for gr in ("agent", "former", "parasite"):
    for a, z in (("specific_m_own", "specific1_own"), ("specific_m_other_used", "specific1_other_used"), ("flex_copies_used", "flex1_copies_used"), ("flex_pairs_used", "flex1_pairs_used"), ("objects_per_goal", "objects_per_goal0"), ("goals_on_object", "goals_on_object0"), ("select_specific", "select0_specific")):
        test(f"{gr} {a} > {z}, {LAST}", g(gr, LAST, a), g(gr, LAST, z))
for k in ("objects_per_goal", "goals_on_object", "specific_m_own", "specific_m_other_used", "flex_copies_used"):
    for a, z in (("agent", "parasite"), ("agent", "former"), ("former", "parasite")):
        for e in upto(50, 250) if k != "specific_m_own" else (LAST,): test(f"{k} {a} > {z}, {e}", g(a, e, k), g(z, e, k))
for gr in ("agent", "former"):
    test(f"{gr} own > other, {LAST}", g(gr, LAST, "specific_m_own"), g(gr, LAST, "specific_m_other_used"))
    for nm, k, k0 in (("objects per goal", "objects_per_goal", "objects_per_goal0"), ("goals on an object", "goals_on_object", "goals_on_object0"), ("other goals achieved", "specific_m_other_used", "specific1_other_used"), ("copies flexible", "flex_copies_used", "flex1_copies_used")):
        x = lambda e: g(gr, e, k); y = lambda e: x(e) - g(gr, e, k0)
        for e in upto(50, 100, 250, 500): test(f"{gr} {nm} > mismatched, {e}", x(e), g(gr, e, k0))
        for e0, e1 in ((50, 250), (50, LAST), (250, LAST)):
            test(f"{gr} {nm} {e1} > {e0}", x(e1), x(e0)); test(f"{gr} {nm} above mismatched {e1} > {e0}", y(e1), y(e0))
for h in (f"{TOP}_95", f"{TOP // 2}_95", f"{2 * TOP}_95", f"{TOP}_80", f"{TOP}_99"):
    R = pd.read_csv(AN / f"goals/res/{LAST:06d}_{h}.csv"); w = lambda gr, k: R[R.group == gr].set_index("seed")[k]
    print(h, "agent %.2f mismatched %.2f parasite %.2f former %.2f" % (w("agent", "flex_copies_used").mean(), w("agent", "flex1_copies_used").mean(), w("parasite", "flex_copies_used").mean(), w("former", "flex_copies_used").mean()))
    test("   agent > mismatched", w("agent", "flex_copies_used"), w("agent", "flex1_copies_used")); test("   agent > parasite", w("agent", "flex_copies_used"), w("parasite", "flex_copies_used"))

head("sharing and sources of movement variety")
h = pd.read_csv(OUT / "tables/sharing_gray.csv"); print(h.drop(columns="seed").agg(["mean", "std"]).round(3).T.to_string())
s = pd.read_csv(OUT / "tables/sources_gray.csv"); print(s.groupby(["epoch", "per_cell"]).mean(numeric_only=True).drop(columns="seed").round(3).to_string())
print("episodes with an event, min and max of the means before 250:", s[s.per_cell == 120].groupby("epoch").n_event.mean().round(0).to_dict())
u = s[s.per_cell == np.where(s.epoch < 250, 120, 40)]; k = lambda e, col: u[u.epoch == e].set_index("seed")[col]
u = u.assign(net=u.I - u.I_null)
for e in upto(50, 100, 250): test(f"I(T;G|C) against shuffled, {e}", k(e, "I"), k(e, "I_null"))
for e0, e1 in ((50, 250), (100, 250), (250, LAST)):
    for col in ("net", "H_T_C", "H_T_GC", "I_obj", "I_fixed", "H_G_C"): test(f"{col} {e1} > {e0}", k(e1, col), k(e0, col))

head("information of the goal region given the group or the object")
t = pd.read_csv(OUT / "tables/groups_table.csv"); t["net"] = t.I - t.I0
print(t.groupby(["effect", "given", "epoch"])[["I", "I0", "HG"]].mean().unstack().round(3).to_string())
for ef in ("touch", "posture", "type"):
    for gv in t.given.unique():
        w = t[(t.effect == ef) & (t.given == gv)].pivot(index="seed", columns="epoch", values="net"); test(f"{ef} given {gv} 250 > 50", w[250], w[50])

head("goal sequences")
a = pd.read_csv(OUT / "seq/seq_stats.csv").set_index("seed"); d = pd.read_csv(OUT / "seq/seq_stats2.csv").set_index("seed")
print("goals per episode %.2f (%.1f-%.1f), at least two %.3f" % (a.mean_goals.mean(), a.mean_goals.min(), a.mean_goals.max(), 1 - a.n1.mean() / 360))
print("distinct %.2f (%.1f-%.1f), a single one %.3f; steps repeat %.1f new %.1f; chains of three %.0f (%d-%d)" % (d.mean_distinct.mean(), d.mean_distinct.min(), d.mean_distinct.max(), d.m1.mean() / 360, d.dur_repeat.median(), d.dur_new.median(), d.n_three.mean(), d.n_three.min(), d.n_three.max()))
for k in ("same_node", "same_C", "same_G"): test(k, a[k], a[k + "_null"])
for k in ("pat_node_ABA", "H_Cnext", "I_G", "nmi_obj", "nmi_C1", "nmi_G1"): test(k, d[k], d[k + "_null"])
