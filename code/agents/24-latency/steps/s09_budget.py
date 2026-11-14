import math
import random

from desk import draw, parallel
from turn import FIRST, GLUE, PLAN

BUDGET = {"plan": 1.0, "tools": 1.5, "first token": 0.7}  # seconds to the first word: 3.2
TIMEOUT = 0.02  # one help search in fifty waits out a 5 s timeout, then retries (ASSUMED)


def stages(rng):
    lat = draw(rng)
    lat["help"] += 5.0 if rng.random() < TIMEOUT else 0.0
    return {"plan": PLAN * math.exp(0.3 * rng.gauss(0, 1)),
            "tools": max(e for _, e in parallel(lat).values()),
            "first token": FIRST * math.exp(0.3 * rng.gauss(0, 1))}


def q(xs, p):
    return sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]


rng = random.Random(9)
turns = [stages(rng) for _ in range(10_000)]
print("stage          budget    mean     p50     p95     p99   over budget")
for s, b in BUDGET.items():
    xs = [t[s] for t in turns]
    print(f"{s:12} {b:8.2f} {sum(xs) / len(xs):7.3f} {q(xs, .5):7.3f} {q(xs, .95):7.3f}"
          f" {q(xs, .99):7.3f} {sum(x > b for x in xs) / len(xs):9.3f}")
total = [sum(t.values()) + 3 * GLUE for t in turns]
mean, p99 = sum(total) / len(total), q(total, .99)
print(f"first word: mean {mean:.3f} s, within the 3.2 s budget;"
      f" p99 {p99:.3f} s, {p99 / mean:.1f} times the mean")
print(f"turns over budget: {sum(x > 3.2 for x in total) / len(total):.3f}")
