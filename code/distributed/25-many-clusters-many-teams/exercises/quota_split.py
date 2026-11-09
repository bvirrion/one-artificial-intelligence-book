"""Exercise 3: team a keeps its largest job's 16 slots or k times what it uses, whichever is more; b and c share the
rest. Mean wait per team, and the cluster's idle share, for k = 1.5, 2, 3 and the original 32."""
import _path  # noqa: F401
from teams import SLOTS, hard, jobs

work = jobs(seed=1)
window = max(j.arrival for j in work)
use_a = sum(j.size * j.runtime for j in work if j.team == "a") / window
for label, a in [(f"k = {k}", max(16, round(k * use_a))) for k in (1.5, 2, 3)] + [("original", 32)]:
    quota = {"a": a, "b": (SLOTS - a) // 2, "c": (SLOTS - a) - (SLOTS - a) // 2}
    result = hard(work, quota)
    waits = ", ".join(f"{t} {sum(w) / len(w):5.1f} h" for t, (w, _) in result.items())
    idle = sum(i for _, i in result.values()) / (SLOTS * window)
    print(f"{label:9s} a {quota['a']:2d}, b {quota['b']:2d}, c {quota['c']:2d}: mean wait {waits}; {idle:.0%} idle")
