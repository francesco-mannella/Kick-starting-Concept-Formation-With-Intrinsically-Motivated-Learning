"""reset_check.py CTRL_DB SWEEP_DB RUN: the control restart must repeat the metrics of the former parasite of the sweep"""
import sqlite3, sys


def read(db):
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    return {(s, k): v for s, k, v in c.execute("select m.step, m.key, m.value from metrics m join runs r on r.id=m.run_id where r.name=?", (sys.argv[3],))}


a, b = read(sys.argv[1]), read(sys.argv[2])
common = [k for k in a if k in b]
diff = [k for k in common if a[k] != b[k] and not (a[k] is None or b[k] is None) and abs(a[k] - b[k]) > 1e-9]
print(f"code check {sys.argv[3]}: {len(common)} values compared, {len(diff)} differ", sorted(diff)[:5])
sys.exit(0 if common and not diff else 1)
