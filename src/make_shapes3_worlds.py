"""Write the shapes3 world files (bar, disc, square; fixed in place, same colour) from the grasp3t worlds."""
import json
from pathlib import Path

import box2dsim
import numpy as np

MODELS = Path(box2dsim.__file__).parent / "models"
# name: (width, height, corners)
SHAPES = {"bar": (0.7, 7.0, 6), "disc": (3.0, 3.0, 12), "square": (5.0, 5.0, 4)}


def corners(width, height, n):
    """Regular polygon with a flat base, stretched to width x height and centred, as in the lab page."""
    a = (2 * np.arange(n) + 1) * np.pi / n - np.pi / 2
    p = np.stack([np.cos(a), np.sin(a)], 1)
    return ((p - p.min(0)) / np.ptp(p, axis=0) - 0.5) * [width, height]


def make():
    for name, shape in SHAPES.items():
        world = json.load(open(MODELS / "grasp3t_s.json"))
        body = next(b for b in world["body"] if b["name"] == "still")
        body["name"] = name
        x, y = corners(*shape).round(6).T.tolist()
        body["fixture"][0]["polygon"]["vertices"] = {"x": x, "y": y}
        json.dump(world, open(MODELS / f"shapes3_{name}.json", "w"), indent=4)
        print(f"shapes3_{name}.json: {shape[2]} corners, {shape[0]} x {shape[1]}")


if __name__ == "__main__":
    make()
