"""The aperture problem: along a straight edge, only the motion across it can be seen."""
import numpy as np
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
    flow = (np.linalg.pinv(m, rcond=0.05) @ rhs[..., None])[..., 0]  # drops a weak direction
    return flow, np.linalg.eigvalsh(m)  # eigenvalues, smallest first


def soft_square(cx, cy, r=9.0, size=32, ss=8):
    """A white square drawn at 8 times the resolution, then averaged: edges move smoothly."""
    fine = (np.arange(size * ss) + 0.5) / ss
    rows, cols = (abs(fine - cy) <= r).astype(float), (abs(fine - cx) <= r).astype(float)
    img = np.outer(rows, cols).reshape(size, ss, size, ss).mean(axis=(1, 3))
    return np.repeat(img[None], 3, axis=0)


dx = dy = 0.6 / np.sqrt(2)  # 0.6 pixels a frame, down and right
video = np.stack([soft_square(10 + k * dx, 10 + k * dy) for k in range(12)])
print(f"true velocity of the square: ({dx:+.3f}, {dy:+.3f}) pixels per frame")
sums = {"corners": [], "vertical edges": [], "horizontal edges": []}
for t in range(1, len(video)):
    a, b = grey(video[t - 1]), grey(video[t])
    flow, eig = lucas_kanade(a, b)
    iy, ix = np.gradient(a)
    strong = eig[..., 1] > 0.05 * eig[..., 1].max()  # some texture
    corner = strong & (eig[..., 0] > 0.2 * eig[..., 1])  # texture in two directions
    edge = strong & (eig[..., 0] < 0.02 * eig[..., 1])  # texture in one direction only
    for name, where in (("corners", corner), ("vertical edges", edge & (abs(ix) > abs(iy))),
                        ("horizontal edges", edge & (abs(iy) > abs(ix)))):
        sums[name].append(flow[where])
for name, flows in sums.items():
    u, v = np.concatenate(flows).mean(axis=0)
    print(f"{name:17s} mean flow ({u:+.3f}, {v:+.3f}) over {len(flows)} frame pairs")
