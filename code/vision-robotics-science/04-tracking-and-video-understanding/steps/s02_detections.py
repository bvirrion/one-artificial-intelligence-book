"""Detections for the tracker: each ball's true box with noise on its corners, sometimes
missed, in a random order in every frame (the detector is not the subject of this chapter)."""
import numpy as np
from lab.detscenes import make_clip
from tracks import detections

clip = make_clip(30)
for miss in (0.0, 0.1):
    dets = detections(clip, miss=miss, visible=0.0)
    counts = np.bincount([len(b) for b, _ in dets], minlength=4)
    print(f"miss rate {miss}: frames with 0, 1, 2, 3 detections {counts.tolist()}")
boxes, ids = detections(clip, miss=0.0, visible=0.0)[22]
for b, k in zip(boxes, ids, strict=True):
    print(f"frame 22: box ({' '.join(f'{v:.1f}' for v in b)}), truly ball {k}")
