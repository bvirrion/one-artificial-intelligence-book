"""Scoring trackers: misses, identity switches and MOTA over 20 clips for the trackers of s03
to s06, now from tracks.py: first with every ball detected, then with balls less than half
visible not detected and one detection in ten missed."""
import numpy as np
from lab.detscenes import make_clip
from tracks import detections, scores, track

trackers = {"nearest": {"cost": "distance"}, "IoU + Hungarian": {"cost": "iou"},
            "+ velocity, coasting": {"cost": "iou", "motion": True, "max_age": 5}}
for visible, miss in [(0.0, 0.0), (0.5, 0.1)]:
    print(f"balls detected if at least {visible:.0%} visible, then missed with probability"
          f" {miss}")
    for name, kw in trackers.items():
        rows = []
        for seed in range(20):
            clip = make_clip(seed)
            dets = detections(clip, miss=miss, seed=seed, visible=visible)
            rows.append(scores(dets, track(dets, **kw), [3] * len(clip.frames)))
        misses, switches = (sum(r[k] for r in rows) for k in ("misses", "switches"))
        mota = np.array([r["MOTA"] for r in rows])
        print(f"  {name:>20}: {misses:3d} misses, {switches:3d} identity switches;"
              f" MOTA {mota.mean():.3f}, lowest clip {mota.min():.3f}")
