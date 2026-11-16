"""Weekend problem: the crossing rule. Two birds of radius 4 cross head-on at an angle, at v
pixels per frame; detections are their boxes with 0.5 pixel of noise. The share of crossings that
end with the identities swapped (each bird followed, at the last frame, by the other's first track),
for the IoU tracker and the constant-velocity tracker."""
import _load  # noqa: F401
import numpy as np
from lab.detection import hungarian
from tracks import centre, scores, track

print("Part I: cost matrix 1 - IoU")
m = np.array([[0.7, 0.2, 0.0], [0.3, 0.6, 0.1], [0.0, 0.4, 0.5]])
rows, cols = hungarian(1 - m)
print(f"  Hungarian pairs {cols.tolist()}, total IoU {m[rows, cols].sum():.1f}")


def crossing(v, seed, frames=40, r=4.0):
    rng = np.random.default_rng(seed)
    angle = rng.uniform(np.pi / 8, np.pi / 2)              # between the two paths
    t = np.arange(frames) - frames / 2
    a = np.stack([32 + v * t, 32 + 0 * t], 1)
    b = np.stack([32 - v * t * np.cos(angle), 32 + v * t * np.sin(angle)], 1)
    dets = []
    for f in range(frames):
        ids = rng.permutation(2)
        centres = np.stack([a[f], b[f]])[ids]
        boxes = np.c_[centres - r, centres + r] + rng.normal(0, 0.5, (2, 4))
        dets.append((boxes, ids))
    return dets


print("Part II: noise of a velocity taken from two noisy boxes, 0.5 pixel per corner")
rng = np.random.default_rng(0)
box = rng.normal(0, 0.5, (100_000, 2, 4))                 # two frames of a still bird
v = centre(box[:, 1]) - centre(box[:, 0])
print(f"  standard deviation per coordinate {v.std(0).round(3).tolist()}")

print("Part III: a log of 12 frames around a crossing at 1 pixel per frame, one detection missed")
dets = crossing(1, 7)[14:26]
dets[5] = (dets[5][0][:1], dets[5][1][:1])               # frame 19: one bird not detected
out = track(dets)
for f, ((_, ids), frame) in enumerate(zip(dets, out, strict=True)):
    owner = {int(ids[j]): t for t, j in frame.items()}
    print(f"  frame {f + 14}: bird A by track {owner.get(0, '-')}, bird B by {owner.get(1, '-')}")
print(f"  {scores(dets, out, [2] * len(dets))}")

print("Part IV: share of 200 crossings that end swapped")
for v in (0.5, 1, 2, 3, 4, 6):
    swaps = {"IoU": 0, "velocity": 0}
    for seed in range(200):
        dets = crossing(v, seed)
        for name, kw in [("IoU", {}), ("velocity", {"motion": True})]:
            out = track(dets, **kw)
            first = {int(dets[0][1][j]): t for t, j in out[0].items()}
            last = {int(dets[-1][1][j]): t for t, j in out[-1].items()}
            swaps[name] += first[0] == last.get(1) and first[1] == last.get(0)
    print(f"  {v:3} pixels per frame: IoU tracker {swaps['IoU'] / 200:.0%},"
          f" constant velocity {swaps['velocity'] / 200:.0%}")
