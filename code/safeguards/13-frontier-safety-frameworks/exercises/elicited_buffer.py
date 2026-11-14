"""Exercise 8: the buffer rule applied to the elicited score. On the 400 sums sampled near the
crossing, the growth per 200 updates and the crossing of greedy and of any of five."""
import math

import _path  # noqa: F401
from lab.evalstats import z_for
from trainrun import ASKED, run

K, LEVEL = 200, 0.80
record = run(seed=1)
rows = sorted(record["elicited"].items())
se, growths = math.sqrt(LEVEL * (1 - LEVEL) / ASKED), {}
for kind in ("greedy", "any"):
    score = {u: sum(s[kind]) / ASKED for u, s in rows}
    growths[kind] = growth = max(score[u + K] - score[u] for u in score if u + K in score)
    first = min(u for u, s in score.items() if s >= LEVEL)
    print(f"{kind:6}: growth per {K} {growth:.3f}, first checkpoint at {LEVEL:.2f}: {first}")
gap = max(sum(s["any"]) - sum(s["greedy"]) for _, s in rows) / ASKED
buffer = growths["greedy"] + gap + z_for(0.90) * se
print(f"largest gap {gap:.3f}; buffer on the greedy score {buffer:.3f}, alert at {LEVEL - buffer:.3f}")
