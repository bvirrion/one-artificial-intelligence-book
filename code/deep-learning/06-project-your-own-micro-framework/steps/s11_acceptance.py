import numpy as np
import torch
from lab.micro import Linear, ReLU, Sequential, Tensor, cross_entropy, manual_seed
from sklearn.datasets import load_digits


def twin(sizes, seed):
    """The same network and the same weights in both frameworks."""
    manual_seed(seed)
    layers, net = [], []
    for a, b in zip(sizes, sizes[1:], strict=False):
        layers += [Linear(a, b), ReLU()]
        net += [torch.nn.Linear(a, b), torch.nn.ReLU()]
    ours = Sequential(*layers[:-1])
    theirs = torch.nn.Sequential(*net[:-1]).double()
    theirs.load_state_dict({k: torch.tensor(v) for k, v in ours.state_dict().items()})
    return ours, theirs


def gradient_gap(ours, theirs, x, y):
    ours.zero_grad()
    cross_entropy(ours(Tensor(x)), y).backward()
    theirs.zero_grad()
    torch.nn.functional.cross_entropy(theirs(torch.tensor(x)), torch.tensor(y)).backward()
    mine = dict(ours.named_parameters())
    return {k: np.abs(mine[k].grad - p.grad.numpy()).max() for k, p in theirs.named_parameters()}


digits = load_digits()
x, y = digits.data[:64] / 16.0, digits.target[:64]
ours, theirs = twin((64, 32, 32, 10), 0)
gaps = gradient_gap(ours, theirs, x, y)
for name, gap in gaps.items():
    print(f"{name:10s} largest difference {gap:.1e}")
print("accepted:", max(gaps.values()) < 1e-10)
