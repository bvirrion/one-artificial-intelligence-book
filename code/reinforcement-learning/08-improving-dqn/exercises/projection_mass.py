"""The corrected projection keeps the mass, and the mean when nothing is clipped."""
import torch
from common import functions

f = functions("s11_categorical.py", "\n\ndef learn(")
project, atoms = f["project"], f["ATOMS"]
probs = torch.softmax(torch.randn(6, 51, generator=torch.Generator().manual_seed(1)) * 0.3, dim=1)
for r, gamma in ((0.0, 1.0), (0.3, 0.9), (1.0, 0.5), (8.0, 0.9)):
    out = project(probs, torch.full((6,), r), gamma)
    before = r + gamma * (probs * atoms).sum(dim=1)
    after = (out * atoms).sum(dim=1)
    print(f"r = {r}, gamma = {gamma}: mass {float(out.sum(dim=1).min()):.6f} to {float(out.sum(dim=1).max()):.6f},"
          f" largest change of the mean {float((after - before).abs().max()):.6f}")
