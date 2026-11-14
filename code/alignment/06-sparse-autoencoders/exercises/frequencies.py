"""Exercise 5: how often each of the 1,024 features fires on held-out text."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from dictionary import activations, dictionary  # noqa: E402

sae = dictionary(m=1024, k=16)
xv, _ = activations("val", windows=256, seed=3)
with torch.no_grad():
    freq = (sae.encode(xv) > 0).float().mean(0)
print(f"positions: {xv.shape[0]}; codes per position: 16 of 1,024 = {16 / 1024:.4f}")
print(f"median firing frequency {freq.median():.4f}, mean {freq.mean():.4f}")
for lo, hi in ((0, 0), (1e-9, 1e-3), (1e-3, 1e-2), (1e-2, 1e-1), (1e-1, 1.0)):
    n = ((freq >= lo) & (freq <= hi)).sum().item() if hi == 0 else \
        ((freq > lo) & (freq <= hi)).sum().item()
    print(f"  firing on {lo:g} to {hi:g} of positions: {n} features")
top = freq.topk(3)
print("most frequent:", ", ".join(f"feature {j} {v:.3f}" for v, j in
                                   zip(top.values, top.indices.tolist(), strict=True)))
