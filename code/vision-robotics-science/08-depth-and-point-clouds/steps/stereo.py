"""Block matching for a rectified pair: for each pixel of the left image, the shift along its
row that makes a small window of the right image most like the left one."""
import numpy as np
from scipy.ndimage import uniform_filter


def grey(image):
    return image.mean(0)


def costs(left, right, max_d, window=7):
    """Sum of squared differences over a window, for each disparity 0..max_d: (max_d+1, H, W).
    Pixels whose shifted window leaves the image get an infinite cost."""
    out = np.full((max_d + 1, *left.shape), np.inf)
    for d in range(max_d + 1):
        diff = np.full(left.shape, np.nan)
        diff[:, d:] = (left[:, d:] - right[:, :left.shape[1] - d]) ** 2
        ssd = uniform_filter(np.nan_to_num(diff, nan=0.0), window) * window ** 2
        ssd[:, :d + window // 2] = np.inf
        out[d] = ssd
    return out


def disparity(left, right, max_d, window=7):
    """Best disparity per pixel, refined to a fraction of a pixel by a parabola through the
    cost at the best shift and its two neighbours; and the best cost itself."""
    c = costs(left, right, max_d, window)
    d = c.argmin(0)
    rows, cols = np.indices(d.shape)
    inner = (d > 0) & (d < max_d)
    lo, mid, hi = (c[np.clip(d + k, 0, max_d), rows, cols] for k in (-1, 0, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        step = np.where(inner, (lo - hi) / (2 * (lo - 2 * mid + hi)), 0.0)
    return d + np.nan_to_num(np.clip(step, -0.5, 0.5)), mid
