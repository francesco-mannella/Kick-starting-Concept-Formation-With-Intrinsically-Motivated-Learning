from pathlib import Path


def edit(path, pairs):
    s = Path(path).read_text()
    for old, new in pairs:
        assert s.count(old) == 1, old
        s = s.replace(old, new)
    Path(path).write_text(s)


edit("supplementary.tex", [
    ("the lowest mean value of the former parasite is 0.53, at epoch 150 (lowest value of single replications: 0.36 to 0.69)",
     "the lowest mean value of the former parasite is 0.51, at epoch 250 (lowest value of single replications: 0.25 to 0.72)"),
    ("The mean alignment of the former parasite is 0.75 at epoch 0, 0.53 at epoch 150 and 0.78 at epoch 1499.",
     "The mean alignment of the former parasite is 0.76 at epoch 0, 0.51 at epoch 250 and 0.79 at epoch 1499."),
    ("it decreases during the first 200 epochs.", "it then decreases gradually over about the first 1100 epochs."),
    ("An episode contains on average 3.6 goals (2.7 to 4.2 across replications), and 0.89 of the episodes",
     "An episode contains on average 3.7 goals (3.4 to 4.1 across replications), and 0.92 of the episodes"),
    ("they share the node in 0.57 of the pairs (shuffled 0.38), the visual group in 0.67 (0.56) and the goal region in 0.87 (0.76)",
     "they share the node in 0.55 of the pairs (shuffled 0.35), the visual group in 0.70 (0.57) and the goal region in 0.80 (0.67)"),
    ("an episode contains on average 2.1 distinct goals (1.7 to 2.6), and 0.43 of the episodes", "an episode contains on average 2.2 distinct goals (1.9 to 2.7), and 0.37 of the episodes"),
    ("(median 15 against 16 steps,", "(median 15 against 17.5 steps,"),
    ("occur in 107 of the 360 episodes of a replication on average (50 to 163). In 0.52 of them the third goal returns to the node of the first (shuffled 0.44; 9 of 10 replications, $p=.004$). $H(C_{k+1}\\mid C_k)$ is 1.41 bits (1.53), and $I(G_{k+1};G_k\\mid C_{k+1})$ is 0.55 bits (0.04)",
     "occur in 125 of the 360 episodes of a replication on average (84 to 167). In 0.41 of them the third goal returns to the node of the first (shuffled 0.35; 10 of 10 replications, $p=.002$). $H(C_{k+1}\\mid C_k)$ is 1.34 bits (1.49), and $I(G_{k+1};G_k\\mid C_{k+1})$ is 0.39 bits (0.05)"),
    ("(normalized mutual information 0.74, shuffled 0.15), with $C_1$ (0.64, 0.11) and with $G_1$ (0.68, 0.09)",
     "(normalized mutual information 0.72, shuffled 0.13), with $C_1$ (0.62, 0.11) and with $G_1$ (0.63, 0.08)"),
    ("shows an episode of seed 107 with four goals, three of them distinct: the second goal is selected again as the third.",
     "shows an episode of seed 100 with four goals, all distinct."),
    ("for the six largest clusters of seed 107:", "for the six largest clusters of seed 100:"),
])
edit("main.tex", [("drops to about 0.53 around epoch 200", "drops to about 0.52 between epochs 200 and 250")])
print("edited")
