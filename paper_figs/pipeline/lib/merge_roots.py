import sqlite3, shutil, sys
from pathlib import Path
main, stage = Path(sys.argv[1]), Path(sys.argv[2])
bak = sqlite3.connect(str(main / "runs.db.before_merge"))
src = sqlite3.connect(str(main / "runs.db")); src.backup(bak); bak.close(); src.close()
c = sqlite3.connect(str(main / "runs.db"), timeout=60)
c.execute("attach database ? as s", (str(stage / "runs.db"),))
have = {r[0] for r in c.execute("select name from runs")}
cols = [r[1] for r in c.execute("pragma table_info(runs)") if r[1] != "id"]
cl = ",".join(cols)
for oid, name in c.execute("select id,name from s.runs order by id").fetchall():
    if name in have:
        print("skip", name); continue
    with c:
        cur = c.execute(f"insert into runs({cl}) select {cl} from s.runs where id=?", (oid,))
        nid = cur.lastrowid
        c.execute("insert into metrics(run_id,step,key,value) select ?,step,key,value from s.metrics where run_id=?", (nid, oid))
        c.execute("insert into media(run_id,step,key,path) select ?,step,key,? || substr(path, length(?)+1) from s.media where run_id=?", (nid, f"{nid}/", f"{oid}/", oid))
    shutil.copytree(stage / "runs_media" / str(oid), main / "runs_media" / str(nid))
    print("merged", name, oid, "->", nid)
c.close()
