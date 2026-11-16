"""Exercise 8: an identity-aware score. Give each ball the track that follows it most often;
count the share of the ball's frames on that track. Over the 20 clips of s07, both regimes."""
from collections import Counter

import _load  # noqa: F401
import numpy as np
from lab.detscenes import make_clip
from tracks import detections, track

trackers = {"nearest": {"cost": "distance"}, "IoU + Hungarian": {"cost": "iou"},
            "+ velocity, coasting": {"cost": "iou", "motion": True, "max_age": 5}}
for visible, miss in [(0.0, 0.0), (0.5, 0.1)]:
    print(f"detected if at least {visible:.0%} visible, missed with probability {miss}")
    for name, kw in trackers.items():
        share = []
        for seed in range(20):
            clip = make_clip(seed)
            dets = detections(clip, miss=miss, seed=seed, visible=visible)
            on = {k: Counter() for k in range(3)}
            for (_, ids), frame in zip(dets, track(dets, **kw), strict=True):
                for t, j in frame.items():
                    on[int(ids[j])][t] += 1
            share += [max(c.values()) / len(clip.frames) for c in on.values()]
        print(f"  {name:>20}: share of frames on the ball's main track {np.mean(share):.3f},"
              f" lowest ball {min(share):.3f}")
