"""Balls that turn: every 15 frames each ball changes direction by 60 to 120 degrees. The
constant-velocity prediction is wrong for a frame after each turn; how wrong, and what it
costs the tracker, every ball detected."""
import numpy as np
from lab.detscenes import make_clip
from tracks import detections, scores, track

for motion in ("constant", "turns"):
    errors, after, switches = [], [], {"IoU + Hungarian": 0, "+ velocity": 0}
    for seed in range(20):
        clip = make_clip(seed, motion=motion)
        c = clip.centres
        predicted = 2 * c[1:-1] - c[:-2]                    # last position + last velocity
        err = np.linalg.norm(predicted - c[2:], axis=-1)    # (frames - 2, balls)
        turn = (np.arange(2, len(c)) % 15 == 1)              # the frame after a turn
        errors.append(err[~turn].ravel())
        after.append(err[turn].ravel())
        dets = detections(clip, miss=0.0, seed=seed, visible=0.0)
        for name, kw in [("IoU + Hungarian", {}), ("+ velocity", {"motion": True})]:
            switches[name] += scores(dets, track(dets, **kw), [3] * 60)["switches"]
    print(f"{motion:>8}: prediction error {np.mean(np.concatenate(errors)):.2f} pixels,"
          f" {np.mean(np.concatenate(after)):.2f} the frame after a turn")
    print(f"          identity switches {switches}")
