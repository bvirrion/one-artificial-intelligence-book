"""Exercise 3: the spectral radius of nn.RNN's recurrent matrix at PyTorch's default start, at three widths."""
import torch
from torch import nn

for hidden in (6, 64, 256):
    radii = []
    for seed in range(5):
        torch.manual_seed(seed)
        W = nn.RNN(16, hidden).weight_hh_l0.detach()
        radii.append(torch.linalg.eigvals(W).abs().max().item())
    print(f"hidden {hidden:3d}: spectral radius over five seeds " + " ".join(f"{r:.2f}" for r in radii))
