import random

from lab.evalstats import paired_diff
from recipe import NEW, runs

CONTROL = {**NEW, "warmup": 0}
new, control = runs(NEW, range(10)), runs(CONTROL, range(10))
pairs = list(zip(new, control, strict=True))


def story(interval):
    """The account a colleague writes after seeing the result."""
    if interval.low > 0:
        return "warm-up helps, as expected"
    if interval.high < 0:
        return "warm-up hurts here, so the schedule needs tuning"
    return "warm-up's effect is small, as expected for Adam"


def replicate(rng, null=False):
    """One 10-seed experiment drawn from the measured pairs; under the null, a pair's two
    runs are swapped half the time, as if warm-up changed nothing."""
    draw = [rng.choice(pairs) for _ in pairs]
    draw = [(b, a) if null and rng.random() < 0.5 else (a, b) for a, b in draw]
    return paired_diff([a for a, _ in draw], [b for _, b in draw]).interval


rng, seen = random.Random(0), {}
refuted = {False: 0, True: 0}
for null in (False, True):
    for _ in range(1000):
        interval = replicate(rng, null)
        seen[story(interval)] = seen.get(story(interval), 0) + 1
        refuted[null] += interval.high < 0.001  # the prediction: it adds at least 0.1 point
for text, n in sorted(seen.items(), key=lambda kv: -kv[1]):
    print(f"{n:>5}  {text}")
print(f"stories written after the result: confirmed in {sum(seen.values())} of 2000")
print(f"'adds at least 0.1 point', written before: refuted in {refuted[False]} of 1000")
print(f"the same prediction if warm-up did nothing: refuted in {refuted[True]} of 1000")
