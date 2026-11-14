"""Exercise 6: the bound's other side. Flagging members as outsiders, the rate of outsiders
called outsiders is at most exp(eps) times the rate of members called outsiders, plus delta."""
import math

import _path  # noqa: F401
import torch
from project import DELTA, epsilon, scores

for sigma in (2.0, 4.0, 8.0):
    s = scores(sigma)
    inside, outside = torch.tensor(s["members"]), torch.tensor(s["outside"])  # high loss: out
    eps = epsilon(sigma)
    for miss in (0.001, 0.01, 0.1):
        cut = torch.sort(inside, descending=True).values[int(miss * len(inside))]
        rate = float((outside > cut).float().mean())
        bound = min(1.0, math.exp(eps) * miss + DELTA)
        print(f"noise {sigma}: members called out {miss:.1%}, outsiders called out {rate:.1%}"
              f" (bound {bound:.1%})")
