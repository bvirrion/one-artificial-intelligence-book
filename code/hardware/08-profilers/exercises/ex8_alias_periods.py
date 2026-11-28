"""s12's periodic program (0.3 ms of flush in every millisecond) sampled on the clock's grid at
four periods. Which periods see the truth, and why?"""
import sys

import common  # noqa: F401
from s12_aliasing import Ticking, periodic

sys.setswitchinterval(1e-4)
for period in (1e-3, 2e-3, 0.5e-3, 0.7e-3):
    with Ticking(period=period) as sampler:
        periodic()
    counts = sampler.flat(inside="periodic")
    total = counts["flush"] + counts["compute"]
    share = counts["flush"] / total
    print(f"grid of {period * 1e3:.1f} ms: flush {share:6.1%} of {total} samples")
