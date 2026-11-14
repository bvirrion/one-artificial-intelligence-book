"""Exercise 6: the toy's hidden space under a rotation and under a stretch."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from toy import Toy, features, train  # noqa: E402

toy = Toy(instances=1, n=20, m=5)
train(toy, 0.9, 0.9 ** torch.arange(20.0))
x = features(1, 20, 10_000, 0.9, torch.Generator().manual_seed(1))
W = toy.W.detach().clone()
Q = torch.linalg.qr(torch.randn(5, 5, generator=torch.Generator().manual_seed(0))).Q
M = torch.diag(torch.tensor([2.0, 1.0, 1.0, 1.0, 0.5]))  # invertible, not a rotation
with torch.no_grad():
    before = toy(x)
    for name, A in (("rotation Q", Q), ("stretch M", M)):
        toy.W.copy_(A @ W)
        print(f"{name}: A^T A = I: {torch.allclose(A.T @ A, torch.eye(5), atol=1e-6)}, "
              f"largest change of output {(toy(x) - before).abs().max():.1e}")
