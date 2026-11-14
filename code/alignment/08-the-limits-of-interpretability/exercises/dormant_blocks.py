"""Exercise 6: s04's split of the patched direction on blocks 2 and 3, at the last
position."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.assistant import assistant  # noqa: E402
from lab.interp import run_with_cache  # noqa: E402
from subspace import direction, pairs, patch_effect, split_direction  # noqa: E402

model, tok = assistant("base")
A, B, ra, rb = test = pairs("test")
print("block   part    share of v   swapped     mean   null part of the push   outside   x")
for block in (0, 1, 2, 3):
    site, v = f"neurons.{block}", direction(block)
    row, null = split_direction(model, block, v)
    ha, hb = (run_with_cache(model, x, [site])[1][site][:, 13] for x in (A, B))
    r, push = row / row.norm(), (hb - ha) @ v
    after = ha @ r + push * row.norm()
    seen = torch.cat([ha @ r, hb @ r])
    outside = ((after < seen.min()) | (after > seen.max())).float().mean()
    over = ((after - ha @ r) / ((hb - ha) @ r)).median()
    for name, d in (("whole", v), ("row", row), ("null", null)):
        with torch.no_grad():
            gain = patch_effect(model, site, 13, d / d.norm(), test)
        extra = (f"   {((hb - ha) @ null / push).mean():21.2f}   {outside:7.2f}   {over:4.2f}"
                 if name == "whole" else "")
        print(f"{block:5}   {name:5}   {d.norm() ** 2:10.2f}   {(gain > 0).float().mean():7.2f}"
              f"   {gain.mean():+6.2f}{extra}")
