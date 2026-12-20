import sys
W = {"davide": 55, "mind2": 43, "mind1": 29, "server": 19}
cnt = {m: 0 for m in W}
jobs = {m: [] for m in W}
for e in (250, 100, 50, 500):
    for s in range(100, 110):
        for c in range(4):
            ok = [m for m in W if m != "mind1" or s >= 105]
            m = min(ok, key=lambda m: cnt[m] / W[m])
            cnt[m] += 1
            jobs[m].append((e, s, c))
for e, s, c in jobs[sys.argv[1]]:
    print(e, s, c)
