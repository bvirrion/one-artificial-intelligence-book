"""Exercise 8: group privacy for a secret planted 16 times, against what deduplication gives."""
import math

import _path  # noqa: F401
from project import DELTA, epsilon, scores, summary

for sigma in (2.0, 4.0, 8.0):
    eps = epsilon(sigma)
    group = 16 * eps
    group_delta = 16 * math.exp(15 * eps) * DELTA
    many, one = summary(scores(sigma))["16x"], summary(scores(sigma, dedup=True))["16x"]
    print(f"noise {sigma}: one record {eps:.2f}; 16 copies {group:.1f} with delta {group_delta:.2g};"
          f" exposure {many:.2f} bits, after dedup {one:.2f} (epsilon {epsilon(sigma, True):.2f})")
