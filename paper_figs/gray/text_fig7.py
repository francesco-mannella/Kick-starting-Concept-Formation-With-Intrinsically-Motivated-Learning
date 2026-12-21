import sys
from pathlib import Path


def edit(path, pairs):
    s = path.read_text()
    for old, new in pairs:
        assert s.count(old) == 1, old
        s = s.replace(old, new)
    path.write_text(s)


d = Path(sys.argv[1])
edit(d / "main.tex", [
    ("and it cannot exceed $H(E \\mid C)$, the variety of effects within a condition.",
     "and it cannot exceed either $H(E \\mid C)$, the variety of effects within a condition, or $H(G \\mid C)$, the variety of goal regions selected within a condition."),
    ("the goal region carries 0.26 bits about touch, out of 0.80 bits of variety in touch within a visual condition, and 0.46 bits about posture, out of 1.71 bits, against 0.02 and 0.07 bits",
     "the goal region carries 0.19 bits about touch, out of 0.81 bits of variety in touch within a visual condition, and 0.35 bits about posture, out of 1.83 bits, against 0.03 and 0.07 bits"),
    ("at epoch 50 the success rate is already 0.81,", "at epoch 50 the success rate is already 0.77,"),
    ("it rises between epochs 50 and 250 from 0.06 to 0.25 bits for touch and from 0.08 to 0.47 bits for posture, in 10 of 10 replications for each effect ($p = .002$)",
     "it rises between epochs 50 and 250 from 0.05 to 0.19 bits for touch and from 0.10 to 0.37 bits for posture, in 9 of 10 replications for each effect ($p = .004$)"),
    ("The difference is partial: at the end of training the goal region accounts for about a third of the variety of touch within a condition, and for about a quarter of that of posture.",
     "The difference is partial: at the end of training the goal region accounts for about a quarter of the variety of touch within a condition, and for about a fifth of that of posture. "
     "These fractions are bounded also by the choice of goal, which is largely determined by what the agent sees: within a condition the goal regions vary by $H(G \\mid C) = 0.79$ bits, "
     "so that $I(G;E \\mid C)$ could not have exceeded 0.79 bits for either effect."),
    ("dashed line: $H(E \\mid C)$, the upper bound of the measure.",
     "dashed line: $H(E \\mid C)$, and dotted line: $H(G \\mid C)$ (mean over replications), the two upper bounds of the measure."),
])
edit(d / "supplementary.tex", [
    ("and its upper bound $H(E\\mid C)$.", "and its two upper bounds, $H(E\\mid C)$ and $H(G\\mid C)$."),
])
