from pathlib import Path


def edit(path, pairs):
    s = Path(path).read_text()
    for old, new in pairs:
        assert s.count(old) == 1, old
        s = s.replace(old, new)
    Path(path).write_text(s)


edit("main.tex", [
    (", 2.09 bits on average", ", 2.15 bits on average"),
    ("which gives $H(C \\mid T) = 1.80$ and $H(T \\mid C) = 2.32$ bits", "which gives $H(C \\mid T) = 1.84$ and $H(T \\mid C) = 2.39$ bits"),
    ("shared by about 1.9 visual groups ($H(C \\mid T) = 0.91$ bits, standard deviation 0.17)", "shared by about 1.8 visual groups ($H(C \\mid T) = 0.86$ bits, standard deviation 0.13)"),
    ("($H(T \\mid C) = 1.42$ bits, standard deviation 0.31)", "($H(T \\mid C) = 1.42$ bits, standard deviation 0.18)"),
    ("removes 0.60 bits of the 1.42, above the 0.12 bits", "removes 0.53 bits of the 1.41, above the 0.11 bits"),
    ("The remaining 0.82 bits", "The remaining 0.89 bits"),
    ("(about two fifths of their variety, a third beyond chance)", "(somewhat under two fifths of their variety, three tenths beyond chance)"),
    ("$I(T;G \\mid C)$ is 0.05 bits at epoch 50 and 0.17 at epoch 100, close to the values obtained with shuffled goals (0.01 and 0.03). It then rises to 0.29 bits at epoch 150, 0.35 at epoch 200 and 0.58 at epoch 250, and stays at that level until the end (0.60 at epoch 1499). "
     "The amount above the shuffled value rises between epochs 50 and 250 in 10 of 10 replications (Wilcoxon signed-rank test, $p = .002$), and between epochs 100 and 250 in 8 of 10 ($p = .01$). "
     "Over the same epochs $H(T \\mid G, C)$ falls from 1.03 bits at epoch 100 to 0.76 at epoch 250 (lower in 7 of 10 replications, $p = .03$), while $H(T \\mid C)$ changes little (1.20 to 1.34 bits, $p = .4$).",
     "$I(T;G \\mid C)$ is 0.13 bits at epoch 50 and 0.27 at epoch 100, already above the values obtained with shuffled goals (0.02 and 0.04; in 9 of 10 replications, $p = .004$). It is 0.23 bits at epoch 150, 0.43 at epoch 200 and 0.46 at epoch 250, and stays near that level until the end (0.53 at epoch 1499). "
     "The amount above the shuffled value rises between epochs 50 and 250 in 9 of 10 replications (Wilcoxon signed-rank test, $p = .004$); between epochs 100 and 250 the rise is not significant (7 of 10, $p = .13$). "
     "From epoch 100 to epoch 250 $H(T \\mid G, C)$ goes from 1.06 to 0.87 bits (lower in 7 of 10 replications, $p = .08$), while $H(T \\mid C)$ does not change (1.33 bits at both)."),
    ("($H(G \\mid C) = 0.09$ bits)", "($H(G \\mid C) = 0.16$ bits)"),
    ("($H(G \\mid C) = 0.69$ bits)", "($H(G \\mid C) = 0.53$ bits)"),
    ("is 0.37 bits at epoch 50 and 0.36 at epoch 250 ($p = .6$)", "is 0.42 bits at epoch 50 and 0.30 at epoch 250 ($p = .2$)"),
    ("it is 0.39 and 0.52 bits ($p = .3$)", "it is 0.46 and 0.45 bits ($p = .6$)"),
    ("(adjusted Rand index 0.46) and hardly with rotation (0.06)", "(adjusted Rand index 0.49) and hardly with rotation (0.06)"),
])
edit("supplementary.tex", [
    ("(about 880 of the 1080 episodes have an event)", "(800 to 970 of the 1080 episodes have an event on average)"),
    ("(0.59 and 0.58 bits)", "(0.45 and 0.46 bits)"),
])
print("edited")
