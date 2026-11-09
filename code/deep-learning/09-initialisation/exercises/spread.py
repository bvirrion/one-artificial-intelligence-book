"""Kaiming holds the average. How far one network's signal strays from it, by depth and width."""
import torch
from lab.nets import init_kaiming, mlp


def final_size(depth, width, seed):
    torch.manual_seed(seed)
    model = init_kaiming(mlp((width, *[width] * depth)))
    h = torch.randn(512, width)
    with torch.no_grad():
        for layer in model:
            h = layer(h)
    return h.pow(2).mean().item()


print("depth  width   Var at the last layer, 16 seeds: smallest, median, largest")
for depth, width in ((10, 64), (30, 64), (50, 64), (50, 256), (50, 1024)):
    values = sorted(final_size(depth, width, seed) for seed in range(16))
    print(f"{depth:5d}  {width:5d}   {values[0]:.3f}   {values[8]:.3f}   {values[-1]:.3f}")
