"""Why the acceptance test needs float64: the same comparison, at single precision."""
import numpy as np
import torch
from sklearn.datasets import load_digits
from torch.nn import functional as F

digits = load_digits()
x, y = digits.data[:64] / 16.0, digits.target[:64]
for dtype in (torch.float64, torch.float32):
    torch.manual_seed(0)
    a = torch.nn.Sequential(torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 10)).to(torch.float64)
    b = torch.nn.Sequential(torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 10)).to(dtype)
    b.load_state_dict({k: v.to(dtype) for k, v in a.state_dict().items()})
    F.cross_entropy(a(torch.tensor(x)), torch.tensor(y)).backward()
    F.cross_entropy(b(torch.tensor(x, dtype=dtype)), torch.tensor(y)).backward()
    gap = max(np.abs(p.grad.numpy() - q.grad.numpy().astype(np.float64)).max()
              for p, q in zip(a.parameters(), b.parameters(), strict=True))
    print(f"{dtype!s:14s} against float64: largest gradient difference {gap:.1e}")
