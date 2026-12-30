"""Groups of episodes that enter the same goal regions in the same order (repeats of a region and returns to it ignored); regions G1-G9 from the largest to the smallest."""
from collections import Counter

import numpy as np


def ranks(G):
    order = np.argsort(-np.bincount(G, minlength=9), kind="stable")
    rank = np.empty(9, int)
    rank[order] = np.arange(9)
    return rank


def merged(x):
    return [v for i, v in enumerate(x) if i == 0 or v != x[i - 1]]


def groups(seqs, G):
    """Most frequent first, only paths of at least two regions: list of (path, episodes)."""
    region = ranks(np.array(G))[np.array(G)] + 1
    paths = [tuple(dict.fromkeys(region[q].tolist())) for q in seqs]
    count = Counter(p for p in paths if len(p) > 1)
    return [(p, [i for i, q in enumerate(paths) if q == p]) for p in sorted(count, key=lambda p: (-count[p], p))]
