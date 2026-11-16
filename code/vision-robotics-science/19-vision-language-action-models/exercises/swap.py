"""Exercise 6: the instruction changed after 10 decisions, from one colour to another with the
same direction. Which block does the model push?"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
import pushworld  # noqa: E402
import rollout  # noqa: E402
import torch  # noqa: E402
import vla  # noqa: E402

model, g = vla.trained(), torch.Generator().manual_seed(0)
pairs = [p for p in vla.SEEN if (pushworld.COLOURS[(pushworld.COLOURS.index(p[0]) + 1) % 4],
                                 p[1]) in vla.SEEN]
runs = [rollout.Episode(p, s, pushworld.Scene(s, *p))
        for p in pairs for s in range(300_000 + 20 * vla.PAIRS.index(p),
                                      300_000 + 20 * vla.PAIRS.index(p) + 10)]
for t in range(pushworld.STEPS):
    words = []
    for r in runs:
        colour = r.pair[0] if t < 10 else \
            pushworld.COLOURS[(pushworld.COLOURS.index(r.pair[0]) + 1) % 4]
        words.append(vla.word_ids(pushworld.instruction(colour, r.pair[1])))
    images = np.stack([r.scene.image() for r in runs])
    states = np.stack([vla.padded(r.scene.state(), 2) for r in runs])
    for r, a in zip(runs, model.act(images, states, words, [0] * len(runs), g), strict=True):
        r.scene.move(a)
moved = Counter()
for r in runs:
    first, colour = r.pair[0], r.moved_most[0]
    second = pushworld.COLOURS[(pushworld.COLOURS.index(first) + 1) % 4]
    moved["first colour" if colour == first else "second colour" if colour == second
          else "none" if colour == "none" else "another"] += 1
print(f"{len(runs)} scenes; the block that moved most:", dict(moved))
