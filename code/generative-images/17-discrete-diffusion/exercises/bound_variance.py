"""The bound on the test digits estimated with one random time per digit, and the spread of
that estimate, against times drawn on an even grid (stratified)."""
import math

import _path  # noqa: F401
import torch
import torch.nn.functional as F
from s03_digits import MASK, TEST, digits_model

model, _ = digits_model()


def per_digit(t, g):
    """The bound's integrand for each test digit at its time t, in bits per pixel."""
    masked = torch.rand(TEST.shape, generator=g) < t[:, None]
    with torch.no_grad():
        logits = model(torch.where(masked, MASK, TEST))
    logits[..., MASK] = float("-inf")
    ce = F.cross_entropy(logits.transpose(1, 2), TEST, reduction="none") * masked
    return ce.sum(1) / (t * 64) / math.log(2)


g, n = torch.Generator().manual_seed(11), len(TEST)
for name in ("uniform t", "stratified t"):
    runs = []
    for _ in range(20):
        u = torch.rand(n, generator=g)
        t = u if name == "uniform t" else (torch.randperm(n, generator=g) + u) / n
        runs.append(float(per_digit(t.clamp(min=1e-3), g).mean()))
    runs = torch.tensor(runs)
    print(f"{name:12s}: mean {runs.mean():.3f}, spread of one estimate {runs.std():.4f}")
for t in (0.05, 0.25, 0.5, 0.95):
    v = per_digit(torch.full((n,), t), g)
    print(f"t = {t:4.2f}: integrand {v.mean():.3f}, spread across digits {v.std():.3f}")
