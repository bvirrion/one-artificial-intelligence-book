"""Anchors: three squares on each cell of an 8 x 8 grid, and the anchors objects claim."""
import numpy as np
from detector import anchors, assign
from lab.detscenes import make_scenes

a = anchors((10.0, 16.0, 24.0))
print(len(a), "anchors; the three of the first cell:", a[:3].astype(int).tolist())
scenes = make_scenes(2000, seed=1)
objects = sum(len(s.boxes) for s in scenes)
for best in (False, True):
    t = [assign(a, s.boxes, best=best) for s in scenes]
    pos, neg = np.mean([(x > 0).sum() for x in t]), np.mean([(x == 0).sum() for x in t])
    alone = [s.boxes[k] for s, x in zip(scenes, t, strict=True)
             for k in range(len(s.boxes)) if not (x == k + 1).any()]
    side = np.median([max(b[2] - b[0], b[3] - b[1]) for b in alone]) if alone else 0
    print(f"best anchor claimed: {best}")
    ignored = len(a) - pos - neg
    print(f"  per image {pos:.2f} positive, {neg:.1f} negative, {ignored:.2f} ignored")
    print(f"  {len(alone)} of {objects} objects with no anchor, median side {side:.0f}")
