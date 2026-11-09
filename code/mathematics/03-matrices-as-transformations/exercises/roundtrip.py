"""Exercise 8: rotate forth and back with the nearest pixel, then with bilinear interpolation."""
import numpy as np
from sklearn.datasets import load_sample_image

crop = load_sample_image("china.jpg").mean(axis=2)[150:214, 200:264]
n = 64
centre = (n - 1) / 2


def rotation(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def nearest(image, x, y):
    return image[int(round(y)), int(round(x))]


def bilinear(image, x, y):
    c, r = int(np.floor(x)), int(np.floor(y))
    c1, r1 = min(c + 1, n - 1), min(r + 1, n - 1)
    fx, fy = x - c, y - r
    top = (1 - fx) * image[r, c] + fx * image[r, c1]
    bottom = (1 - fx) * image[r1, c] + fx * image[r1, c1]
    return (1 - fy) * top + fy * bottom


def rotate(image, deg, sample):
    inv = rotation(deg).T
    out = np.full((n, n), np.nan)
    for row in range(n):
        for col in range(n):
            x, y = inv @ np.array([col - centre, row - centre]) + centre
            if 0 <= x <= n - 1 and 0 <= y <= n - 1:
                out[row, col] = sample(image, x, y)
    return out


ys, xs = np.mgrid[0:n, 0:n]
keep = np.hypot(xs - centre, ys - centre) <= 22


def roundtrip(sample):
    """Rotate by 30 degrees and back, then compare with the crop on a central disc."""
    there = rotate(crop, 30, sample)
    back = rotate(np.where(np.isnan(there), 0.0, there), -30, sample)
    gaps = np.abs(back[keep] - crop[keep])
    return gaps.mean(), np.mean(gaps == 0)


def pattern(x, y):
    return 128 + 100 * np.sin(x / 4) * np.cos(y / 5)


def against_truth(sample):
    """Rotate a smooth pattern whose rotated form is known exactly."""
    inv = rotation(30).T
    out = rotate(pattern(xs.astype(float), ys.astype(float)), 30, sample)
    u = inv[0, 0] * (xs - centre) + inv[0, 1] * (ys - centre) + centre
    v = inv[1, 0] * (xs - centre) + inv[1, 1] * (ys - centre) + centre
    return np.abs(out[keep] - pattern(u, v)[keep]).mean()


print("central pixels:", int(keep.sum()))
for name, sample in (("nearest", nearest), ("bilinear", bilinear)):
    err, same = roundtrip(sample)
    truth = against_truth(sample)
    print(f"{name:<9} round trip: error {err:.3f}, pixels returned exactly {same:.3f}; against truth: {truth:.3f}")
