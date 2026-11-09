"""n lines in general position cut the plane into 1 + n + n(n-1)/2 regions. How many does a grid see?"""
import torch
from lab.nets import mlp

axis = torch.linspace(-30, 30, 1500)
grid = torch.cartesian_prod(axis, axis)
for n in (2, 4, 8, 16):
    found = []
    for seed in range(5):
        torch.manual_seed(seed)
        model = mlp((2, n, 2))
        with torch.no_grad():
            bits = (model[0](grid) > 0).long()
        found.append(torch.unique(bits, dim=0).shape[0])
    print(f"n = {n:2d}: bound {1 + n + n * (n - 1) // 2:4d}, seen {found}")
