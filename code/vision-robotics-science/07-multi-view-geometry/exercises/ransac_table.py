"""Exercise 3: RANSAC draws for 99 % confidence, N = log(0.01) / log(1 - w^s), for samples
of s = 5, 7 and 8 matches and inlier shares w from 0.9 to 0.5."""
import numpy as np

for s in (5, 7, 8):
    row = [int(np.ceil(np.log(0.01) / np.log(1 - w ** s))) for w in (0.9, 0.8, 0.7, 0.5)]
    print(f"s = {s}: inliers 90/80/70/50 %: N = {row}")
