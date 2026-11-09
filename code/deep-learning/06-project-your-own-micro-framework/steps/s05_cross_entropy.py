import numpy as np
import torch
from lab.micro import Tensor, cross_entropy


def naive(logits, targets):
    e = logits.exp()
    return -(e * Tensor(1.0 / e.sum_rows().data)).log().pick(np.arange(len(targets)), targets).mean()


rng = np.random.default_rng(0)
base, y = rng.normal(size=(4, 3)), np.array([0, 2, 1, 1])
for scale in (1, 100, 1000):
    logits = base * scale
    ours = cross_entropy(Tensor(logits), y).data
    theirs = torch.nn.functional.cross_entropy(torch.tensor(logits), torch.tensor(y)).item()
    with np.errstate(all="ignore"):
        direct = naive(Tensor(logits), y).data
    print(f"logits x{scale:<5d} ours {ours:10.4f}  torch {theirs:10.4f}  no shift {direct:10.4f}")
