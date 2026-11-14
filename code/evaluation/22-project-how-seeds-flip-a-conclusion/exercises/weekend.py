"""Weekend problem: the reversal rate on digits over seeds per method and an equal tuning
budget, the cost of each design in training runs, and the cheapest design under 5%."""
import random
import sys
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from flips import claim, draw, reversal  # noqa: E402

est, low, high, _ = claim("digits")
print(f"reference: digits B - A {est:+.2f} [{low:+.2f}, {high:+.2f}]")
designs = []
for k in (1, 2, 3, 4):
    row = []
    for s in (1, 2, 3, 5, 10, 20):
        r = reversal("digits", n=4000, seeds=s, budget=(k, k))
        row.append(r)
        designs.append((2 * s * k, s, k, r))
    print(f"budget {k} rates each: " + " ".join(f"{r:.3f}" for r in row))
under = sorted(d for d in designs if d[3] < 0.05)
if under:
    runs, s, k, r = under[0]
    print(f"cheapest under 5%: {s} seeds, {k} rates each, {runs} runs, reversal {r:.3f}")
else:
    print("no design here is under 5%; lowest", min(d[3] for d in designs))
for f in (1.0, 2.0, 4.0):
    print(f"20 seeds, 4 rates, test {f:g} times the pool: "
          f"{reversal('digits', n=4000, seeds=20, frac=f, budget=(4, 4)):.3f}")
for k in (1, 2, 4):
    rng = random.Random(0)
    d = [draw("digits", rng, seeds=20, budget=(k, k)) for _ in range(2000)]
    print(f"20 seeds, {k} rates each: B - A averages {mean(d):+.2f}, sd {stdev(d):.2f}")
