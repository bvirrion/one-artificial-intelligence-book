"""Dense optical flow by brightness constancy: Lucas-Kanade on 5x5 windows."""
import numpy as np
from lab.clips import make_clip
from scipy import ndimage


def grey(frame, blur=2.0):
    """Brightness, smoothed so that its derivatives exist away from the edges."""
    return ndimage.gaussian_filter(frame.mean(axis=0).astype(np.float64), blur)


def lucas_kanade(a, b, window=5):
    """Flow (u, v) per pixel from a to b: least squares of Ix u + Iy v + It = 0."""
    iy, ix = np.gradient((a + b) / 2)
    it = b - a
    sxx, sxy, syy, sxt, syt = (ndimage.uniform_filter(f, window)  # window means
                               for f in (ix * ix, ix * iy, iy * iy, ix * it, iy * it))
    m = np.stack([np.stack([sxx, sxy], -1), np.stack([sxy, syy], -1)], -2)  # (H, W, 2, 2)
    rhs = -np.stack([sxt, syt], -1)
    flow = (np.linalg.pinv(m) @ rhs[..., None])[..., 0]  # (H, W, 2); pinv: see the next step
    return flow, np.linalg.eigvalsh(m)  # eigenvalues, smallest first


clip = make_clip(4, frames=16, size=32, objects=1, speed=(0.6, 0.6), shapes=("disc",),
                 radius=(6.0, 6.0), directions=("down and right",), starts=((12.0, 12.0),))
dx, dy = clip.tracks[0, 1] - clip.tracks[0, 0]  # constant: the disc never reaches a wall
print(f"true velocity of the disc: ({dx:+.3f}, {dy:+.3f}) pixels per frame")
errors, means = [], []
for t in range(1, len(clip.video)):
    flow, eig = lucas_kanade(grey(clip.video[t - 1]), grey(clip.video[t]))
    seen = eig[..., 0] > 0.05 * eig[..., 0].max()  # windows with texture in two directions
    true = clip.tracks[0, t] - clip.tracks[0, t - 1]
    errors.append(np.median(np.linalg.norm(flow[seen] - true, axis=1)))
    means.append(flow[seen].mean(axis=0))
    if t == 6:
        u, v = means[-1]
        print(f"frame 6: {seen.sum()} usable pixels, mean flow ({u:+.3f}, {v:+.3f})")
u, v = np.mean(means, axis=0)
print(f"all {len(means)} frame pairs: mean flow ({u:+.3f}, {v:+.3f}); "
      f"median error of one pixel {np.mean(errors):.3f}")
