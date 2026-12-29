"""local_queue.py: all training and replays of this machine's seeds (SEEDS), as single-thread jobs that start when their inputs exist.
Order of the list = priority. A job is done when it exits 0 and its output files exist (marker runs/q/<job>.ok); it is tried 3 times.
Stopping the queue (its pid only: runs/queue.pid) leaves the running jobs alive (pid in runs/q/<job>.run); a new queue, also of newer code, waits for them.
With ONLY=<regex> it does part of the jobs; ASSUME=1 then takes the inputs from the other jobs as present.
Log: runs/queue.log; measured time and memory: runs/queue_jobs.tsv. SLOTS_FILE (runs/slots) changes the number of slots while running."""
import os, re, shutil, signal, subprocess as sp, sys, time
from pathlib import Path

from config import AN, OUT, PIPE, SEEDS, STUDY, SWEEP

EPOCHS = int(os.environ.get("EPOCHS", 1500)); LAST = EPOCHS - 1
RESET_EPOCHS = int(os.environ.get("RESET_EPOCHS", 500))
SMOKE = EPOCHS < 1500
MIN_FREE, MIN_DISK = float(os.environ.get("MIN_FREE_G", 5)), float(os.environ.get("MIN_DISK_G", 5))
PY, SRC, LIB = os.environ["PY"], PIPE.parent.parent / "src", PIPE / "lib"
Q = STUDY / "runs/q"; RESET = AN / f"reset/{os.environ['PART']}"; A = SWEEP / "analysis"
OPTS = sp.run(["bash", "-c", f"eval \"$(sed -n '/^OPTS=(/,/goal_uniform_fallback/p' {PIPE}/00_sweep.sh)\"; printf '%s\\0' \"${{OPTS[@]}}\""], capture_output=True, text=True, check=True).stdout.split("\0")[:-1]
assert any("shapes3tri" in o for o in OPTS) and any("snapshot_every" in o for o in OPTS), OPTS
ARMS = ("pol", "comp", "polcomp", "sens")
# peak memory in GB, measured on the paper's seed 100 and in the first hours of this study
GB = (("ent_", 5.7), ("parasite_", 3), ("aff_|gain_|early_", 2.7), ("former_|events_", 2.5), ("goals_.*_0$|r5s5_", 2.4), ("free_", 2.1), ("goals_", 1.7), ("reset_check|reset_weights", 1), ("reset_|demos_", 1.5), ("", 2))
jobs = []


def st(kind, s, e, root=SWEEP):
    return Path(root) / f"{kind}_{s}/simulations/{kind}_{s}/storage/{e:06d}"


def job(name, cmd, need=(), out=(), gb=None, **env):
    gb = gb or next(v for k, v in GB if re.match(k, name))
    jobs.append(dict(name=name, cmd=[str(c) for c in cmd], need=list(need), out=[Path(o) for o in out], gb=gb, env={k: str(v) for k, v in env.items()}, tries=0))


def launch(root, s, stage, epochs):
    return [PY, SRC / "launch_fig567.py", "--root", root, "--seeds", s, "--epochs", epochs, "--pretrain-epoch", LAST, "--stages", stage, "--max-parallel", 1, "--force", *OPTS]


def build():
    if os.environ["PART"] == "mind2" and os.environ.get("SKIP"):
        job("davide", ["bash", LIB / "fetch_davide.sh"], gb=.1)
    for s in SEEDS:
        job(f"parasite_{s}", launch(SWEEP, s, "parasite", EPOCHS), out=[st("parasite", s, LAST) / "main.dump.npy"])
    for s in SEEDS:
        job(f"former_{s}", launch(SWEEP, s, "former", EPOCHS), [f"parasite_{s}"], [st("former", s, LAST) / "main.dump.npy"])
    job("reset_weights", [PY, LIB / "former_reset.py", "--sweep", SWEEP, "--out", RESET, "--seeds", f"{SEEDS[0]}-{SEEDS[-1]}", "--epoch", LAST],
        [f"parasite_{s}" for s in SEEDS], [st("parasite", SEEDS[-1], LAST, RESET / "sens") / "weights-parasite.npy"])
    job("reset_ctrl", launch(RESET / "ctrl", SEEDS[0], "former", 20), ["reset_weights"])
    job("reset_check", [PY, LIB / "reset_check.py", RESET / "ctrl/runs.db", SWEEP / "runs.db", f"former_{SEEDS[0]}"], ["reset_ctrl", f"former_{SEEDS[0]}"])
    for s in SEEDS:
        for a in ARMS:
            job(f"reset_{a}_{s}", launch(RESET / a, s, "former", RESET_EPOCHS), ["reset_weights"], [st("former", s, RESET_EPOCHS - 1, RESET / a) / "main.dump.npy"])
    gain = lambda root, s, stage: [PY, SRC / "gain_offline.py", "--root", root, "--seeds", s, "--stages", stage, "--parallel", 1, "--skip-done"]
    for s in SEEDS:
        job(f"demos_{s}", [PY, "-c", f"import policy_demos as p; p.evaluate_all('{SWEEP}', '{A}/demos_work', [{s}], 20, 300, {LAST})"], [f"parasite_{s}"],
            [A / f"demos_work/seed_{s}/parasite_{s}/simulations/parasite_{s}/storage/final_ckpt/eval/trajectory_df.csv"])
        job(f"aff_{s}", [PY, SRC / "behaviour_affordance.py", "record", "--root", SWEEP, "--seeds", f"{s}-{s}", "--epoch", LAST, "--out", A / "aff_records", "--parallel", 1], [f"parasite_{s}"], [A / f"aff_records/aff_{s}.npz"])
        job(f"r5s5_{s}", [PY, "-c", f"import episode_record as er; er.record('{SWEEP}', {s}, {LAST}, 'r5s5', '{A}')"], [f"parasite_{s}"], [A / f"records/r5s5_{s}.npz"])
    for s in SEEDS:
        for stage in ("parasite", "former"):
            job(f"gain_{stage}_{s}", gain(SWEEP, s, stage) + ["--every", 250], [f"{stage}_{s}"])
            job(f"early_{stage}_{s}", gain(SWEEP, s, stage) + ["--every", 50, "--early", 500], [f"gain_{stage}_{s}"])
        for a in ARMS:
            job(f"early_{a}_{s}", gain(RESET / a, s, "former") + ["--every", 50, "--early", RESET_EPOCHS], [f"reset_{a}_{s}"])
    free = (10, 20, 30, 40, 50, 100, 250, 500, 1000, 1499) if not SMOKE else (10, LAST)
    for s in SEEDS:
        for who, d in (("agent", "first_goal_agent"), ("par", "first_goal_par")):
            files = [AN / f"emp/{d}/{k}_{s}_{e:06d}.npz" for k in ("free", "touch") for e in free]
            job(f"free_{who}_{s}", ["bash", "-ec", "; ".join(f"[ -f {f} ] && [ -f {t} ] || {PY} {LIB}/free_{who}.py {SWEEP} {s} {e} {AN}/emp/{d}" for f, t, e in zip(files, files[len(free):], free))], [f"parasite_{s}"], files)
        if not SMOKE:
            ev = A / "events_lost"
            job(f"events_{s}", [PY, LIB / "events_run.py"], [f"parasite_{s}", f"former_{s}"],
                [ev / f"{c}_{s}_{e:06d}.json" for c in ("agent", "parasite", "former_parasite") for e in (0, 250, 500, 750, 1000, 1250, 1499)], SEEDS=s, NPROC=1)
            job(f"ent_{s}", [PY, LIB / "ent_record.py", "gray", 1], [f"parasite_{s}"], SEEDS=s)
    for e in (1499, 500, 250, 100, 50) if not SMOKE else (LAST,):
        for s in SEEDS:
            for g in ("agent", "parasite", "former"):
                for c in range(4) if not SMOKE else (0,):
                    job(f"goals_{g}_{s}_{e}_{c}", ["bash", PIPE / "45_goals.sh"], [f"{'former' if g == 'former' else 'parasite'}_{s}"],
                        [AN / f"goals/out/{g}_{s}_{e:06d}_{c}.npz"], SEEDS=s, REPLAY_ONLY=1, NPROC=1, NOCAP=1, JOBS=f"{g} {s} {e} {c}")
    # tables of step 45, one per replication (its random numbers depend on the seed only), joined by goals_join.py
    for e, top, pct in [(e, 10, 95) for e in (1499, 500, 250, 100, 50)] + [(1499, 5, 95), (1499, 20, 95), (1499, 10, 80), (1499, 10, 99)] if not SMOKE else ():
        for s in SEEDS:
            job(f"gtable_{s}_{e}_{top}_{pct}", [PY, LIB / "goals_analyse.py", e, "agent,parasite,former", 1], [f"goals_{g}_{s}_{e}_{c}" for g in ("agent", "parasite", "former") for c in range(4)],
                [AN / f"goals/res_seed/{s}/{e:06d}_{top}_{pct}.csv"], SEEDS=s, TOP=top, PCT=pct, RES=AN / f"goals/res_seed/{s}")


def log(*m):
    with (STUDY / "runs/queue.log").open("a") as f:
        print(time.strftime("%F %T"), *m, file=f, flush=True)


def available():
    return int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text()).group(1)) / 1e6


def rss(pgid):
    """Memory of a job: resident pages of the processes of its group."""
    total = 0
    for p in Path("/proc").glob("[0-9]*"):
        try:
            f = (p / "stat").read_text().rsplit(")", 1)[1].split()
            total += int(f[21]) * 4096 / 1e9 if int(f[2]) == pgid else 0
        except (OSError, IndexError):
            pass
    return total


def alive(name):
    """Pid of a job started by an earlier queue and still running."""
    try:
        pid, start = (Q / f"{name}.run").read_text().split()
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(pid) if f[19] == start and f[0] != "Z" else 0
    except (OSError, ValueError):
        return 0


def slots():
    f = STUDY / "runs/slots"
    return int(f.read_text()) if f.exists() else int(os.environ.get("SLOTS", 15))


def main():
    build()
    only = os.environ.get("ONLY")
    if only:
        jobs[:] = [j for j in jobs if re.match(only, j["name"])]
    if os.environ.get("SKIP"):
        jobs[:] = [j for j in jobs if not re.match(os.environ["SKIP"], j["name"])]
    names = {j["name"] for j in jobs}; assert len(names) == len(jobs)
    Q.mkdir(parents=True, exist_ok=True)
    for r in [SWEEP] + [RESET / a for a in ("ctrl", *ARMS)]:
        r.mkdir(parents=True, exist_ok=True)
        sp.run([PY, "-c", f"import localwandb; localwandb.connect('{r}/runs.db')"], check=True)
    for d in (AN / "emp/first_goal_agent", AN / "emp/first_goal_par", A / "aff_records", A / "events_lost"):
        d.mkdir(parents=True, exist_ok=True)
    done = {f.stem for f in Q.glob("*.ok")}
    wait = [j for j in jobs if j["name"] not in done]
    running, failed, note = [], set(), 0
    old = {j["name"]: j for j in wait if alive(j["name"])}
    wait = [j for j in wait if j["name"] not in old]
    (STUDY / "runs/queue.pid").write_text(str(os.getpid()))
    log(f"start: {len(jobs)} jobs, {len(wait)} to do, seeds {SEEDS[0]}-{SEEDS[-1]}, slots {slots()}, still running {len(old)}: {' '.join(old)}")
    while wait or running or old:
        now = time.time()
        for n, j in list(old.items()):
            if not alive(n):
                del old[n]
                if j["out"] and all(o.exists() for o in j["out"]):
                    (Q / f"{n}.ok").touch(); done.add(n); log("finished after the restart", n)
                else:
                    wait.insert(0, j)
        for j in list(running):
            j["peak"] = max(j["peak"], rss(j["p"].pid))
            rc = j["p"].poll()
            if rc is None:
                continue
            running.remove(j)
            missing = [o for o in j["out"] if not o.exists()]
            ok = rc == 0 and not missing
            with (STUDY / "runs/queue_jobs.tsv").open("a") as f:
                print(j["name"], round(now - j["t"]), round(j["peak"], 2), rc, len(missing), sep="\t", file=f)
            if ok:
                (Q / f"{j['name']}.ok").touch(); done.add(j["name"])
            else:
                j["tries"] += not j.get("killed")
                log("FAILED" if not j.get("killed") else "requeued", j["name"], f"exit {rc}, {len(missing)} outputs missing, try {j['tries']}")
                j["killed"] = False
                failed.add(j["name"]) if j["tries"] >= 3 else wait.insert(0, j)
        dead = [j for j in wait if any(n in failed for n in j["need"])]
        for j in dead:
            wait.remove(j); failed.add(j["name"]); log("blocked", j["name"])
        if running and available() < 2:
            j = max(running, key=lambda j: j["t"])
            j["killed"] = True; log("low memory, stopping", j["name"]); os.killpg(j["p"].pid, signal.SIGKILL)
            time.sleep(5); continue
        free, disk = available(), shutil.disk_usage(STUDY).free / 1e9
        # memory that young jobs will still take
        free -= sum(max(0, j["gb"] - rss(j["p"].pid)) for j in running) + sum(max(0, j["gb"] - rss(alive(n))) for n, j in old.items() if alive(n))
        done |= {f.stem for f in Q.glob("*.ok")}
        for j in list(wait):
            if len(running) + len(old) >= slots() or disk < MIN_DISK or free - j["gb"] < MIN_FREE:
                break
            if not all(n in done or (n not in names and os.environ.get("ASSUME")) for n in j["need"]):
                continue
            wait.remove(j)
            out = (Q / f"{j['name']}.out").open("a")
            j.update(t=time.time(), peak=0.0, p=sp.Popen(["nice", "-n", "5", *j["cmd"]], cwd=SRC, env=os.environ | j["env"], stdout=out, stderr=sp.STDOUT, start_new_session=True))
            (Q / f"{j['name']}.run").write_text(f"{j['p'].pid} " + Path(f"/proc/{j['p'].pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
            running.append(j); free -= j["gb"]
        if now - note > 600:
            note = now
            log(f"running {len(running) + len(old)}, waiting {len(wait)}, done {len(done & names)}, failed {len(failed)}, load {os.getloadavg()[0]:.0f}, free {available():.0f} G, disk {disk:.0f} G")
        time.sleep(3)
    log("ALL DONE" if not failed else f"ENDED, not done: {' '.join(sorted(failed))}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
