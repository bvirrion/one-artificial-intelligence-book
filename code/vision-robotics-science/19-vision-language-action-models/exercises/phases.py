"""Exercise 4: the fine-tuned model's failures on the seen pairs, by what went wrong."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
import pushworld  # noqa: E402
import rollout  # noqa: E402
import vla  # noqa: E402


def kind(r):
    moved, k = r.scene.moved(), pushworld.COLOURS.index(r.pair[0])
    along = moved[k] @ np.array(pushworld.DIRECTIONS[r.pair[1]])
    others = np.delete(np.linalg.norm(moved, axis=1), k).max()
    if r.success:
        return "success"
    if np.linalg.norm(moved, axis=1).max() < pushworld.SIDE:
        return "no block moved"
    if others >= pushworld.SIDE and along < pushworld.GOAL:
        return "another block pushed"
    if others >= pushworld.SIDE:
        return "named block pushed, another moved"
    return "named block pushed too little"


runs = rollout.episodes(vla.trained(), vla.SEEN)
for name, n in Counter(kind(r) for r in runs).most_common():
    print(f"{name:34s} {n:3d} of {len(runs)}")
