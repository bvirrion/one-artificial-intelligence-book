"""Exercise 6: estimating a detector's precision from a sample of its detections, as on a corpus with no truth. The
two-capitalised-words detector of s05: its true precision on names, and the estimates from samples of 100."""
import math
import random

from _step import run

ns = run("s05_names.py", stop="examples = score(")
pages, planted, find = ns["pages"], ns["planted"], ns["find"]
detections = []
for p in pages:
    want = {r["value"].lower() for r in planted(p) if r["kind"] == "name"}
    detections += [t.lower() in want for k, t in find(p["gold"]) if k == "name"]
truth = sum(detections) / len(detections)
print(f"name detections: {len(detections):,}; true precision {truth:.3f}")


def wilson(k, n, z=1.96):
    """The 95 % Wilson interval of a proportion k / n."""
    centre, half = (k + z * z / 2) / (n + z * z), z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return centre - half, centre + half


rng = random.Random(0)
for _ in range(5):
    k = sum(rng.sample(detections, 100))
    lo, hi = wilson(k, 100)
    print(f"a sample of 100: {k} right, estimate {k / 100:.2f}, 95 % interval {lo:.3f} to {hi:.3f}")
covered = 0
for _ in range(2000):
    lo, hi = wilson(sum(rng.sample(detections, 100)), 100)
    covered += lo <= truth <= hi
print(f"intervals of 2,000 samples that contain the true precision: {covered / 2000:.3f}")
