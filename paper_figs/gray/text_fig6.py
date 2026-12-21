from pathlib import Path

p = Path("main.tex")
s = p.read_text()
for old, new in [
    ("In c and d, zero indicates no dependence on the policy or on the movement, respectively. Mean $\\pm$ s.d. over 10 replications.}",
     "In c and d, zero indicates no dependence on the policy or on the movement, respectively. Mean $\\pm$ s.d. over 10 replications; in a and d, over the replications that have a value at that epoch (3 to 4 for the parasite in d).}"),
    ("the success rate is 0.81 after 50 epochs, 0.88 after 200, and 0.96 at the end of training (standard deviation 0.06 across replications)",
     "the success rate is 0.77 after 50 epochs, 0.93 after 200, and 0.99 at the end of training (standard deviation 0.04 across replications)"),
    ("about 0.50 at epoch 200, 0.70 at epoch 500, and 0.84 at epoch 1499 (standard deviation 0.04)",
     "about 0.58 at epoch 200, 0.75 at epoch 500, and 0.85 at epoch 1499 (standard deviation 0.05)"),
    ("it rises to 0.45 at epoch 250 and settles at about 0.31 at epoch 1499 (standard deviation 0.11)",
     "it rises to 0.38 at epoch 250 and settles at about 0.34 at epoch 1499 (standard deviation 0.09)"),
    ("(0.46 at epoch 1499, standard deviation 0.07): with a movement of the same type, 72\\% of the replays still reach a match event, with a movement of a different type only 27\\%",
     "(0.45 at epoch 1499, standard deviation 0.10): with a movement of the same type, 71\\% of the replays still reach a match event, with a movement of a different type only 26\\%"),
    ("(0.75 against 0.84 at epoch 1499)", "(0.76 against 0.85 at epoch 1499)"),
    ("(0.10 against 0.96 for the active agent at epoch 1499, standard deviation 0.17)", "(0.04 against 0.99 for the active agent at epoch 1499, standard deviation 0.11)"),
    ("($-0.01$, standard deviation 0.05)", "($-0.03$, standard deviation 0.06)"),
    ("(0.14 against 0.46 at epoch 1499; lower in all 6 replications in which the parasite has events)",
     "(0.13 against 0.45 at epoch 1499; lower in all 4 replications in which the parasite has events)"),
    ("a match event in only 12\\% of the evaluation episodes, and in 4 of the 10 replications in none", "a match event in only 7\\% of the evaluation episodes, and in 6 of the 10 replications in none"),
    ("only differences larger than about 0.15 in success can be resolved", "only differences larger than about 0.1 in success can be resolved"),
    ("starts high (0.74, inherited from the parasitic phase), drops to about 0.55 around epoch 150 as active experience revises its predictor, and then rises again to 0.78 at epoch 1499",
     "starts high (0.78, inherited from the parasitic phase), drops to about 0.53 around epoch 200 as active experience revises its predictor, and then rises again to 0.79 at epoch 1499"),
    ("(0.21 against 0.81 at epoch 50, 0.74 against 0.88 at epoch 200), and only later approaches it (0.94 against 0.96 at epoch 1499)",
     "(0.13 against 0.77 at epoch 50, 0.34 against 0.93 at epoch 200), and only later approaches it (0.90 against 0.99 at epoch 1499)"),
    ("the former parasite after a median of 300 epochs", "the former parasite after a median of 600 epochs"),
    ("its success above the null policy (0.38) and its fraction of events lost (0.41) at epoch 1499", "its success above the null policy (0.34) and its fraction of events lost (0.42) at epoch 1499"),
]:
    assert s.count(old) == 1, old
    s = s.replace(old, new)
p.write_text(s)
print("edited")
