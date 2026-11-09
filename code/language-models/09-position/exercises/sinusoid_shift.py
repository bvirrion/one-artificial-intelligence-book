"""Exercise 6: PE(p + k) is a fixed linear map of PE(p), a block of 2 x 2 rotations, the same for every p."""
import torch
from positions import sinusoids

T, d = 64, 16
table = sinusoids(T, d).double()
w = 10000 ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
for k in (1, 5, 20):
    M = torch.zeros(d, d, dtype=torch.float64)
    for i, wi in enumerate(w.tolist()):
        c, s = torch.cos(torch.tensor(k * wi)), torch.sin(torch.tensor(k * wi))
        M[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = torch.stack([torch.stack([c, s]), torch.stack([-s, c])])
    error = (table[:-k] @ M.T - table[k:]).abs().max().item()
    print(f"k = {k:2d}: largest error over {T - k} positions {error:.1e}")
