"""Exercise 8: the interval of the holdout's difference at 26 weeks, with each customer-week
counted as an observation of its own, against each customer counted once."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from desk import LAUNCH, desk  # noqa: E402
from lab.evalstats import unpaired_diff  # noqa: E402

RUNS, WEEKS = 200, 26
covered = {"customer-weeks": 0, "customers": 0}
for seed in range(RUNS):
    tickets, joined, held = desk(seed=seed)
    known = joined < LAUNCH
    t, h = tickets[known, LAUNCH:LAUNCH + WEEKS], held[known]
    true = -0.08 * t[h].mean()  # the effect in tickets a customer a week
    for unit, (a, b) in (("customer-weeks", (t[~h].ravel(), t[h].ravel())),
                         ("customers", (t[~h].mean(1), t[h].mean(1)))):
        iv = unpaired_diff(a, b).interval
        covered[unit] += iv.covers(true)
        if seed == 0:
            print(f"{unit:14}: n {iv.n:7}, difference {iv.fmt(4)}, "
                  f"half-width {iv.width / 2:.4f}")
for unit, n in covered.items():
    print(f"{unit:14}: the interval covers the true effect in {n / RUNS:.3f} of {RUNS} desks")
