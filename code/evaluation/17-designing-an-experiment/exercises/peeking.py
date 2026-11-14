"""Exercise 7: optional stopping. Under the null of s05 (each seed's pair swapped half the
time), an experimenter runs 10 seeds, then adds them one at a time up to 40, and stops at the
first interval that excludes zero. How often does a warm-up that does nothing come out
'significant'?"""
import random
import sys
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from recipe import NEW, runs  # noqa: E402

new, control = runs(NEW, range(10)), runs({**NEW, "warmup": 0}, range(10))
diffs = [a - b for a, b in zip(new, control, strict=True)]


def significant(xs):
    """A normal-approximation 95% interval for the mean excludes zero."""
    se = stdev(xs) / sqrt(len(xs))
    return se > 0 and abs(mean(xs)) > 1.96 * se


rng, fixed, peeked = random.Random(0), 0, 0
for _ in range(2000):
    xs = [rng.choice(diffs) * rng.choice((-1, 1)) for _ in range(40)]  # warm-up does nothing
    fixed += significant(xs)
    peeked += any(significant(xs[:n]) for n in range(10, 41))
print(f"40 seeds fixed in advance: significant in {fixed} of 2000")
print(f"stop at the first significant look: significant in {peeked} of 2000")
