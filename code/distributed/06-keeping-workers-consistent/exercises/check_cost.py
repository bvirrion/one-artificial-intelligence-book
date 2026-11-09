"""Exercise: two ways to compare replicas. A sum of the weights is cheap to send; a hash of their bytes is exact."""
import hashlib

import torch

torch.manual_seed(1)
w = torch.randn(1000)


def checksum(t):
    return t.double().sum().item()


def digest(t):
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()[:12]


changes = {"one weight nudged by 1e-6": lambda t: t.index_add_(0, torch.tensor([7]), torch.tensor([1e-6])),
           "two weights swapped": lambda t: t.index_copy_(0, torch.tensor([3, 9]), t[[9, 3]].clone()),
           "one weight moved to another position": lambda t: t.copy_(t.roll(1))}
print(f"{'replica':38s} {'sum of the weights':>22s}  digest")
print(f"{'reference':38s} {checksum(w):22.15f}  {digest(w)}")
for name, change in changes.items():
    other = change(w.clone())
    print(f"{name:38s} {checksum(other):22.15f}  {digest(other)}")
