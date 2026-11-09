"""The density of a = tanh(u), u ~ Normal(0.5, 1): the formula with and without the correction of s07, and a
histogram of 2,000,000 samples."""
import numpy as np
import torch
from common import HERE, OUT

names, text = {}, (HERE / "steps/s07_squash.py").read_text(encoding="utf8")
exec(text[:text.index("\ntorch.manual_seed")], names)
OUT.mkdir(parents=True, exist_ok=True)
a = torch.linspace(-0.995, 0.995, 200, dtype=torch.float64)
u = torch.atanh(a)
with open(OUT / "squash.csv", "w", encoding="utf8") as f:
    f.write("a,corrected,uncorrected\n")
    for x, ok, raw in zip(a, *(names["squashed_log_prob"](u, 0.5, 1.0, c).exp() for c in (True, False)), strict=True):
        f.write(f"{x:.4f},{ok:.4f},{raw:.4f}\n")
torch.manual_seed(0)
samples = torch.tanh(0.5 + torch.randn(2_000_000, dtype=torch.float64)).numpy()
counts, edges = np.histogram(samples, bins=40, range=(-1, 1), density=True)
with open(OUT / "squash_hist.csv", "w", encoding="utf8") as f:
    f.write("a,density\n")  # left edges, and the right edge again at the end, as a bar chart of intervals reads them
    for left, c in zip(edges[:-1], counts, strict=True):
        f.write(f"{left:.3f},{c:.4f}\n")
    f.write(f"{edges[-1]:.3f},{counts[-1]:.4f}\n")
