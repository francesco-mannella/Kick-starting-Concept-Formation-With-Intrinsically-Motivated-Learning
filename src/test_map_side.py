import numpy as np
import pandas as pd

from early_measures import early_rows, node_groups
from map_flexibility import grid
from size_effect import WINDOW, window_node

NODES = np.array([[3, 15], [4, 5]])


def frame():
    parts = []
    for ep, (x, y) in enumerate(NODES):
        g = pd.DataFrame({"episode_id": ep, "tr_id": ep, "prototype_x": float(x), "prototype_y": float(y)}, index=np.arange(WINDOW))
        parts.append(g.assign(**{f"s{i}": 0.0 for i in range(40)}, **{f"d{j}": 0.0 for j in range(1, 6)}))
    return pd.concat(parts)


def test_nodes_stay_distinct_at_side_20():
    episodes = pd.DataFrame({"context": [1, 2], "rotation": [0.0, 0.0]})
    ids = [75, 85]
    assert (window_node(frame(), 20)[:, 0] == ids).all()
    assert (np.where(node_groups(frame(), episodes, 400, 1)[0] >= 0)[0] == ids).all()
    assert list(early_rows(frame(), episodes, 0, [10], 20).node) == ids
    assert (grid(np.array(ids), 20) == NODES).all()
