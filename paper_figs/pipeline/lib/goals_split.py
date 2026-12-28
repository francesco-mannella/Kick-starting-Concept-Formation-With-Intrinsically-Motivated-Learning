"""goals_split.py "main:n host:n ..." < jobs: shares the goal replays of step 45 between the main machine (first) and other hosts, one job (group seed epoch chunk) per process. Log: runs/goals_split.log"""
import os, subprocess as sp, sys, threading, time
from collections import Counter, deque

from config import AN, PIPE, STUDY, SWEEP

REL = STUDY.relative_to(os.path.expanduser("~"))
SSH = ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=30"]
RSYNC = ["rsync", "-a", "-e", " ".join(SSH[:1] + SSH[2:])]
HOSTS = [(h, int(n)) for h, n in (x.split(":") for x in sys.argv[1].split())]
(AN / "goals/log").mkdir(parents=True, exist_ok=True); (AN / "goals/out").mkdir(exist_ok=True)
jobs = deque(tuple(x.split()) for x in sys.stdin if x.strip())
total, left, tries, lock, copied = len(jobs), len(jobs), Counter(), threading.Lock(), {}


def log(*m):
    with (STUDY / "runs/goals_split.log").open("a") as f:
        print(time.strftime("%F %T"), *m, file=f, flush=True)


def name(j):
    return f"{j[0]}_{j[1]}_{int(j[2]):06d}_{j[3]}.npz"


def replay(host, main, j, out):
    call = lambda cmd, **k: sp.run(cmd, stdout=out, stderr=sp.STDOUT, **k).returncode == 0
    env = f"REPLAY_ONLY=1 SEEDS={j[1]} NPROC=1 MEM=4G JOBS='{' '.join(j)}'"
    if main:
        return call(["bash", "-c", f"{env} bash {PIPE}/45_goals.sh"])
    run = f"{'former' if j[0] == 'former' else 'parasite'}_{j[1]}"
    ck = f"{run}/simulations/{run}/storage/{int(j[2]):06d}"
    with lock:
        guard = copied.setdefault((host, ck), threading.Lock())
    with guard:
        if not call(RSYNC + ["-R", "--exclude", "data*.npy", ck, f"{host}:{REL}/runs/sweep/"], cwd=SWEEP):
            return False
    return (call(SSH + [host, f"STUDY=$HOME/{REL} {env} bash {REL}/goals_code/paper_figs/pipeline/45_goals.sh"])
            and call(RSYNC + [f"{host}:{REL}/analyses/goals/out/{name(j)}", f"{AN}/goals/out/"]))


def worker(host, main):
    global left
    failed = 0  # in a row: a machine that keeps failing is left out
    while failed < 3:
        with lock:
            if not left:
                return
            j = jobs.popleft() if jobs else None
        if j is None:
            time.sleep(5)
            continue
        t = time.time()
        with (AN / f"goals/log/{'_'.join(j)}.{host}.out").open("w") as out:
            ok = replay(host, main, j, out) and (AN / "goals/out" / name(j)).exists()
        with lock:
            tries[j] += not ok
            if ok or tries[j] == 3:
                left -= 1
            else:
                jobs.append(j)
            log(host, "done" if ok else f"FAILED try {tries[j]}", *j, f"{(time.time() - t) / 60:.1f} min, left {left} of {total}")
        failed = 0 if ok else failed + 1
        if not ok:
            time.sleep(60)


def host_workers(host, n, main):
    if not main:
        code = PIPE.parent.parent
        if sp.run(SSH + [host, f"mkdir -p {REL}/runs/sweep"]).returncode or sp.run(RSYNC + ["--delete", "--exclude", ".git", f"{code}/", f"{host}:{REL}/goals_code/"]).returncode:
            log(host, "FAILED: code not copied, host not used")
            return
    log(host, "start", n, "processes")
    pool = [threading.Thread(target=worker, args=(host, main)) for _ in range(n)]
    for p in pool:
        p.start()
        time.sleep(2)  # sshd refuses many connections opened at once
    for p in pool: p.join()


hosts = [threading.Thread(target=host_workers, args=(h, n, i == 0)) for i, (h, n) in enumerate(HOSTS)]
for h in hosts: h.start()
for h in hosts: h.join()
bad = [j for j, n in tries.items() if n == 3]
log("ALL DONE" if not bad and not left else f"ENDED, {len(bad)} jobs failed 3 times")
sys.exit(bool(bad or left))
