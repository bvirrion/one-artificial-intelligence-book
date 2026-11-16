"""What changes between frames: the share of pixels that differ from the frame before."""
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

diff = np.abs(np.diff(video, axis=0)).max(axis=1)  # (F - 1, H, W): over the channels
changed = (diff > 0.5 / 255).mean(axis=(1, 2))  # a pixel changes if an 8-bit value would
print("share of pixels that change, frames 1-8:", " ".join(f"{s:.3f}" for s in changed[:8]))
print(f"mean over the clip {changed.mean():.3f}: {1 - changed.mean():.1%} of a frame repeats")
