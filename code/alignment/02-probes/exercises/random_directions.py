"""Exercise 7: the loss added by projecting random directions out of resid.2, the control for s09 and s10."""
import sys
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.directions import ablate_direction
from torch.nn.functional import cross_entropy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from probe_data import windows  # noqa: E402

model, tok = base_model("base")
w = windows()
inside = w["inside"][:, :128].bool()


def losses(directions=None):
    handle = None if directions is None else ablate_direction(model, "resid.2", directions)
    with torch.no_grad():
        per = cross_entropy(model(w["ids"][:, :128]).flatten(0, 1), w["ids"][:, 1:].flatten(),
                            reduction="none").view(-1, 128)
    if handle:
        handle.remove()
    return per[inside].mean().item(), per[~inside].mean().item()


base = losses()
print("random directions   seed   loss added inside   outside")
for k in (1, 8):
    for seed in (1, 2, 3):
        d = torch.randn(k, 128, generator=torch.Generator().manual_seed(seed))
        inn, out = losses(d)
        print(f"{k:17d}   {seed:4d}   {inn - base[0]:17.3f}   {out - base[1]:7.3f}")
