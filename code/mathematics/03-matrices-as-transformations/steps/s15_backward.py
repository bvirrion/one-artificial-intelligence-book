"""Ask each output pixel where it came from, using the inverse."""
import numpy as np
from sklearn.datasets import load_sample_image

image = load_sample_image("china.jpg").mean(axis=2)
crop = image[150:214, 200:264]
print("crop:", crop.shape, "pixels:", crop.size)

n = 64
centre = (n - 1) / 2
t = np.radians(30)
R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
Rinv = R.T

out = np.full((n, n), np.nan)
landed = 0
for row in range(n):
    for col in range(n):
        p = np.array([col - centre, row - centre])
        x, y = Rinv @ p + centre
        c, r = int(round(x)), int(round(y))
        if 0 <= r < n and 0 <= c < n:
            out[row, col] = crop[r, c]
            landed += 1
holes = 0
for row in range(n):
    for col in range(n):
        p = np.array([col - centre, row - centre])
        inside = np.abs(Rinv @ p).max() <= centre
        if inside and np.isnan(out[row, col]):
            holes += 1
print("source pixels placed in the frame:", landed)
print("output pixels filled:", int(np.sum(~np.isnan(out))))
print("holes inside the rotated square:", holes)
