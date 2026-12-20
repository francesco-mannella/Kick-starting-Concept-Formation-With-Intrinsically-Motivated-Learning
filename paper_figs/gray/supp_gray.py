import sys
from pathlib import Path

R = Path.home() / "tmp/kss/paper_figs"
O = R / "gray/out/supp"
raw = Path(sys.argv[1]).read_text().replace("\x00", "")
bump = raw[:raw.index("@@STATS")]
seq = raw[raw.index("@@STATS"):].replace("@@", "").rstrip() + "\n"
(O / "fig_bump_input.txt").write_text(bump)
(O / "fig_seq_input.txt").write_text(seq)


def run(name, inp, pairs=()):
    src = (R / name).read_text()
    src = src.replace(f'"{R}/{inp}"', repr(str(O / inp))).replace('"/home/fmannella/Dropbox/Projects/current/Kick-starting-Docs/plots/"', repr(str(O) + "/"))
    assert "Dropbox" not in src
    for old, new in pairs:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    exec(compile(src, name, "exec"), {"__name__": "__main__"})


run("fig_bump.py", "fig_bump_input.txt")
# gray prototypes are luminance on a white background, so they are shown as stored
run("fig_seq.py", "fig_seq_input.txt", [('1 - np.clip(np.array(s["visual"]).reshape(24, 24)[::-1], 0, 1)', 'np.clip(np.array(s["visual"]).reshape(24, 24)[::-1], 0, 1)'), ('for n in arm + ["movable"] for p in st[n]', 'for n in arm + ["movable", "still"] for p in st.get(n, [])'),
    ('for p in st["movable"]:', 'for p in st.get("movable", st.get("still")):')])
