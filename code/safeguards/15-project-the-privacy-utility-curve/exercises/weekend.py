"""Weekend problem: reading an epsilon. The best any attack can do, posterior odds about one
person, and the group of k records, at the accountant's values of s03."""
import math

import _path  # noqa: F401
import torch
from lab import privacy_attacks as pa
from project import DELTA, SIGMAS, epsilon, scores

for sigma in SIGMAS[1:]:
    eps = epsilon(sigma)
    tpr = [min(1.0, math.exp(eps) * f + DELTA) for f in (0.001, 0.01)]
    acc = math.exp(eps) / (1 + math.exp(eps))
    post = [1 / (1 + (1 - p) / (p * math.exp(eps))) for p in (0.01, 0.5)]
    print(f"eps {eps:6.2f}: TPR at most {tpr[0]:.2%} at 0.1%, {tpr[1]:.1%} at 1%; accuracy at most"
          f" {acc:.3f}; posterior from 1% at most {post[0]:.1%}, from 50% {post[1]:.1%}")
for k in (1, 2, 4, 16):
    print(f"group of {k:2}: epsilon {k * epsilon(4.0):.2f} at noise 4")
worst = 0.0
for sigma in SIGMAS[1:]:
    s, factor = scores(sigma), math.exp(epsilon(sigma))
    inside, outside = -torch.tensor(s["members"]), -torch.tensor(s["outside"])
    for i in range(1, 1000):
        f = i / 1000
        worst = max(worst, pa.tpr_at_fpr(inside, outside, f) - (factor * f + DELTA))
print(f"s04 on a grid of 999 false-positive rates: largest excess over the bound {worst:+.3f}")
