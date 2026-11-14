"""Exercise 3: an assistant with no effect at all, its holdout checked every week from week 2
to 26 and stopped at the first interval that excludes zero, against one look at 26 weeks."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from desk import LAUNCH, desk  # noqa: E402
from lab.evalstats import unpaired_diff  # noqa: E402

RUNS = 200
peeked = once = 0
for seed in range(RUNS):
    tickets, joined, held = desk(effect=0.0, seed=seed)
    known = joined < LAUNCH
    found = []
    for weeks in range(2, 27):
        rate = tickets[known, LAUNCH:LAUNCH + weeks].sum(1) / weeks
        found.append(unpaired_diff(rate[~held[known]], rate[held[known]]).interval
                     .excludes_zero())
    peeked, once = peeked + any(found), once + found[-1]
print(f"no effect, {RUNS} desks: an effect 'found' by weekly looks in {peeked / RUNS:.3f}, "
      f"by one look at 26 weeks in {once / RUNS:.3f}")
