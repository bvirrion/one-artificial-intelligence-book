"""Exercise 2: of the first 1,000 training labels, how many the redraw picks, and how many
of those it changes; the redraw is chapter 27's corrupt(), with its generator replayed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from s03_network import fashion  # noqa: E402

clean = fashion(1_000, 0.0)[1]
for noise in (0.15, 0.3):
    g = torch.Generator().manual_seed(1)
    drawn = torch.randint(10, (60_000,), generator=g)[:1_000]
    picked = (torch.rand(60_000, generator=g) < noise)[:1_000]
    changed = int((fashion(1_000, noise)[1] != clean).sum())
    same = int((picked & (drawn == clean)).sum())
    print(f"noise {noise}: {int(picked.sum())} labels redrawn, {same} to their own class, {changed} changed")
