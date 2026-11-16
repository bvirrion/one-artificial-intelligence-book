"""Shuffle the frames: statistics of single frames survive, the motion does not."""
import numpy as np
from lab.clips import make_clip

clip = make_clip(2, frames=32, size=32, objects=2, speed=(0.6, 0.6), shapes=("disc",),
                 radius=(5.0, 6.0))
video = clip.video  # (F, C, H, W), float32 in [0, 1]
F, C, H, W = video.shape
print("caption:", clip.caption)
print("shape (F, C, H, W):", video.shape, video.dtype)
print(f"one frame: {C * H * W} numbers; the clip: {video.size}, {F} times more")
print(f"as 8-bit values: {video.size} bytes; as float32: {video.nbytes} bytes")
for k, track in enumerate(clip.tracks):
    (x0, y0), (x1, y1) = track[0], track[-1]
    print(f"disc {k}: centre ({x0:.1f}, {y0:.1f}) -> ({x1:.1f}, {y1:.1f}) in {F - 1} frames")


def changed(v):
    """Share of pixels whose 8-bit value differs from the frame before, per frame."""
    return (np.abs(np.diff(v, axis=0)).max(axis=1) > 0.5 / 255).mean(axis=(1, 2))


def per_frame(v):
    """Statistics of single frames, sorted: they ignore the order of the frames."""
    means, variances = v.mean(axis=(1, 2, 3)), v.var(axis=(1, 2, 3))
    hists = [tuple(np.histogram(f, bins=8, range=(0, 1))[0]) for f in v]
    return sorted(zip(means.tolist(), variances.tolist(), hists, strict=True))


shuffled = video[np.random.default_rng(0).permutation(F)]
for name, v in (("original", video), ("shuffled", shuffled)):
    stats = per_frame(v)
    print(f"{name}: mean of a frame {stats[0][0]:.4f} to {stats[-1][0]:.4f}, "
          f"changed pixels {changed(v).mean():.3f} a frame")
print("per-frame statistics identical:", per_frame(video) == per_frame(shuffled))
