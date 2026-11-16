"""Back to chapter 4's turning balls: the tracker's constant-velocity guess replaced by a
Kalman filter per track, on each box corner and its velocity. A turn is a surprise the filter
absorbs instead of a prediction it trusts blindly. Identity switches over the same 20
clips."""
import sys
from pathlib import Path

import numpy as np
from lab.detection import hungarian, iou
from lab.detscenes import make_clip

CHAPTER_4 = Path(__file__).resolve().parents[2] / "04-tracking-and-video-understanding"
sys.path.insert(0, str(CHAPTER_4 / "steps"))
from tracks import detections, scores, track  # noqa: E402

F = np.array([[1.0, 1.0], [0.0, 1.0]])


def kalman_track(dets, accel=0.3, noise=0.5):
    """Per track: a mean (4 corners, 4 velocities), one 2 x 2 covariance for all corners."""
    means, covs, out = [], [], []
    Q = accel**2 * np.array([[0.25, 0.5], [0.5, 1.0]])
    for boxes, _ in dets:
        for t in range(len(means)):                                     # predict every track
            means[t] = np.r_[means[t][:4] + means[t][4:], means[t][4:]]
            covs[t] = F @ covs[t] @ F.T + Q
        frame = {}
        if means and len(boxes):
            m = iou(np.array([mu[:4] for mu in means]), boxes)
            for i, j in zip(*hungarian(1 - m), strict=True):
                if m[i, j] > 0:
                    gain = covs[i][:, 0] / (covs[i][0, 0] + noise**2)
                    surprise = boxes[j] - means[i][:4]
                    means[i] = means[i] + np.r_[gain[0] * surprise, gain[1] * surprise]
                    covs[i] = covs[i] - np.outer(gain, covs[i][0])
                    frame[int(i)] = int(j)
        for j in sorted(set(range(len(boxes))) - set(frame.values())):  # new tracks
            frame[len(means)] = j
            means.append(np.r_[boxes[j], np.zeros(4)])
            covs.append(np.diag([noise**2, 4.0]))
        out.append(frame)
    return out


switches = {"no motion": 0, "velocity (ch. 4)": 0, "Kalman": 0}
for seed in range(20):
    dets = detections(make_clip(seed, motion="turns"), miss=0.0, seed=seed, visible=0.0)
    for name, tracked in (("no motion", track(dets)),
                          ("velocity (ch. 4)", track(dets, motion=True)),
                          ("Kalman", kalman_track(dets))):
        switches[name] += scores(dets, tracked, [3] * 60)["switches"]
print("turning balls, 20 clips, identity switches:")
for name, count in switches.items():
    print(f"  {name:>16}: {count}")
