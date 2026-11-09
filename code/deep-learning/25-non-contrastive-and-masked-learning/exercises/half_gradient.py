"""Exercise 3: with no predictor, the symmetric loss with the stop-gradient has half the gradient."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_detector import negative_cosine  # noqa: E402


def gradient(stop):
    g = torch.Generator().manual_seed(0)
    z1 = torch.randn(16, 64, generator=g).requires_grad_()
    z2 = torch.randn(16, 64, generator=g).requires_grad_()
    t1, t2 = (z1.detach(), z2.detach()) if stop else (z1, z2)
    loss = (negative_cosine(z1, t2) + negative_cosine(z2, t1)) / 2
    loss.backward()
    return torch.cat([z1.grad, z2.grad])


if __name__ == "__main__":
    held, free = gradient(stop=True), gradient(stop=False)
    print(f"largest |held - free / 2|: {(held - free / 2).abs().max():.1e}")
    print(f"length ratio held / free:  {held.norm() / free.norm():.4f}")
