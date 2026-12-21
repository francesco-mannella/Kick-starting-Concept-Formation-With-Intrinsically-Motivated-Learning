from pathlib import Path


def edit(path, pairs):
    s = Path(path).read_text()
    for old, new in pairs:
        assert s.count(old) == 1, old
        s = s.replace(old, new)
    Path(path).write_text(s)


s = Path("main.tex").read_text()
a = s.index("Averaged over the first 500 epochs, the former parasite has a success rate of 0.63")
b = s.index("A fresh predictor sets the predicted alignment of every node to zero")
s = s[:a] + ("Averaged over the first 500 epochs, the former parasite has a success rate of 0.36 against 0.85 for the active agent, and half of its replications do not reach a success rate of 0.8 within these epochs. "
    "A fresh alignment predictor closes most of this gap (success 0.75, contact 0.30 against 0.12 for the former parasite and 0.38 for the active agent; median of 200 epochs to reach a success rate of 0.8, against 150 for the active agent), and so does a fresh policy map (success 0.74, contact 0.35, median of 250 epochs). "
    "Both remain below the active agent in success (Wilcoxon $p=.03$ and $p=.002$). Replacing both gives values close to the active agent (success 0.82, contact 0.37, median of 150 epochs). "
    "Fresh sensory maps do not help (success 0.32, contact 0.10, not different from the former parasite, $p=.36$ and $p=.10$), so the aligned maps inherited from the parasitic phase are not what slows the former parasite down. ") + s[b:]
Path("main.tex").write_text(s)
edit("main.tex", [
    ("The inherited predictor instead reports a high alignment that the parasite reached without controlling the environment, and this is enough to slow down active learning; which of these effects matters most was not tested.",
     "The inherited predictor instead reports a high alignment that the parasite reached without controlling the environment, and this slows down active learning, as the inherited policy map does; which of these effects matters most was not tested."),
    ("black ticks: medians, with replications that do not reach the criterion ranked last.",
     "black ticks: medians, with replications that do not reach the criterion ranked last (no median is drawn when half of the replications do not reach it)."),
])
edit("supplementary.tex", [
    ("this happens for 1 former parasite and for 4 runs with new sensory maps.", "this happens for 5 former parasites, 1 run with a new predictor and 8 runs with new sensory maps."),
])
print("edited")
