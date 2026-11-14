"""Exercise 3: s05 with the paper's importances, 0.7^i instead of 0.9^i."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from toy import Toy, train  # noqa: E402

sparsity = torch.tensor([0.0, 0.7, 0.9, 0.97, 0.99, 0.999])
for base in (0.9, 0.7):
    model = Toy(instances=len(sparsity), n=20, m=5)
    train(model, sparsity, base ** torch.arange(20.0))
    stored = (model.W.detach().norm(dim=1) > 0.5).sum(1)
    pairs = zip(sparsity.tolist(), stored.tolist(), strict=True)
    print(f"importance {base}^i: stored at sparsity "
          + ", ".join(f"{s:.3f}: {k}" for s, k in pairs))
