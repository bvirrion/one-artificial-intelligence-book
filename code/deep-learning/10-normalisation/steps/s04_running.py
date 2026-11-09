import torch
from torch import nn

torch.manual_seed(0)
layer = nn.BatchNorm1d(1)
print("feeding batches of 64 drawn with mean 3 and standard deviation 2; momentum", layer.momentum)
for step in range(1, 101):
    layer(torch.randn(64, 1) * 2 + 3)
    if step in (1, 2, 10, 30, 100):
        mean, var = layer.running_mean.item(), layer.running_var.item()
        print(f"  after {step:3d} batches  running mean {mean:.3f}  running var {var:.3f}  "
              f"weight left on the start 0.9^k = {0.9**step:.3f}")
