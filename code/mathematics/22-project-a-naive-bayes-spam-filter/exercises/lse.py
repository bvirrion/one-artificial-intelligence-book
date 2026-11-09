"""Exercise 5: log-sum-exp, its bounds, and a list of minus infinities."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import math  # noqa: E402

from s11_posterior import logsumexp  # noqa: E402

for values in ([0.0, 0.0], [-1123.0, -1292.4], [1000.0, 999.0, 998.0], [-5.0] * 1000):
    lse = logsumexp(values)
    bound = max(values) + math.log(len(values))
    print(f"n = {len(values):>4}: max {max(values):9.2f}   lse {lse:9.4f}   max + ln n {bound:9.4f}")
print("all minus infinity:", logsumexp([-math.inf, -math.inf]))
