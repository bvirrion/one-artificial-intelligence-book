import torch
from lab.assistant import assistant
from lab.interp import run_with_cache
from subspace import direction, pairs, patch_effect, split_direction

model, tok = assistant("base")
A, B, ra, rb = test = pairs("test")
for block in (0, 1):
    site, v = f"neurons.{block}", direction(block)
    row, null = split_direction(model, block, v)  # v = row + null, the output map kills null
    print(f"neurons.{block}: part   share of v   answer swapped    mean")
    for name, d in (("whole", v), ("row", row), ("null", null)):
        with torch.no_grad():
            gain = patch_effect(model, site, 13, d / d.norm(), test)
        print(f"            {name:5}  {d.norm() ** 2:10.2f}   {(gain > 0).float().mean():14.2f}"
              f"   {gain.mean():+6.2f}")
    ha, hb = (run_with_cache(model, x, [site])[1][site][:, 13] for x in (A, B))
    r = row / row.norm()
    push = (hb - ha) @ v  # how far the whole patch moves along v
    from_null = (hb - ha) @ null / push  # the part of that push the null part supplies
    after = ha @ r + push * row.norm()  # A's coordinate along the row part, after the patch
    seen = torch.cat([ha @ r, hb @ r])
    outside = ((after < seen.min()) | (after > seen.max())).float().mean()
    overshoot = ((after - ha @ r) / ((hb - ha) @ r)).median()
    print(f"  the null part supplies {from_null.mean():.2f} of the push along v")
    print(f"  along the row part, {outside:.2f} of patched prompts land outside every real "
          f"prompt's range,\n  moved {overshoot:.2f} times as far as the other prompt sits (median)")
