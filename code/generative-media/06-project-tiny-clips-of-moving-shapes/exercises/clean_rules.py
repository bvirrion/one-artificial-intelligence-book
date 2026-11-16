"""Exercise 1: how many drawn clips each rule of clean() turns away."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab import clips  # noqa: E402
from s01_spec import NAMES, STEP  # noqa: E402

rng, why = np.random.default_rng(5), Counter()
for _ in range(2000):
    heads = [str(h) for h in rng.choice(list(STEP), 2)]
    c = clips.make_clip(int(rng.integers(2**31)), objects=2, occluder=True, radius=(2.5, 3.5),
                        speed=(0.75, 1.25), shapes=("square", "disc"), colours=NAMES,
                        directions=heads)
    bar = (abs(c.video[0] - 0.5) < 0.01).all(axis=(0, 1))
    rules = {"same colour": c.shapes[0][1] == c.shapes[1][1],
             "hidden": (c.masks[:, :4] & ~bar).sum(axis=(-2, -1)).min() < 4,
             "touching": (c.masks[0, :4] & c.masks[1, :4]).any(),
             "early bounce": (np.diff(np.sign(np.diff(c.tracks[:, :4], axis=1)), axis=1)
                              != 0).any()}
    why.update(k for k, v in rules.items() if v)
    why["kept"] += not any(rules.values())
for k, v in why.most_common():
    print(f"{k:>12}: {v / 2000:.1%}")
