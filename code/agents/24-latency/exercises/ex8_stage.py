"""Exercise 8: which stage to work on. s09's turns with one change at a time: the plan, the
tools or the first token 20 % faster, or the help search's timeout cut from 5 s to 1 s."""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from desk import draw, parallel  # noqa: E402
from turn import FIRST, GLUE, PLAN  # noqa: E402


def first_word(rng, plan=1.0, tools=1.0, first=1.0, timeout=5.0):
    lat = draw(rng)
    lat["help"] += timeout if rng.random() < 0.02 else 0.0
    return (plan * PLAN * math.exp(0.3 * rng.gauss(0, 1))
            + tools * max(e for _, e in parallel(lat).values())
            + first * FIRST * math.exp(0.3 * rng.gauss(0, 1)) + 3 * GLUE)


def q(xs, p):
    return sorted(xs)[int(p * len(xs))]


for name, kw in (("as in s09", {}), ("plan 20 % faster", {"plan": 0.8}),
                 ("tools 20 % faster", {"tools": 0.8}),
                 ("first token 20 % faster", {"first": 0.8}),
                 ("timeout 1 s", {"timeout": 1.0})):
    rng = random.Random(9)
    xs = [first_word(rng, **kw) for _ in range(10_000)]
    print(f"{name:24}: mean {sum(xs) / len(xs):.3f} s, p99 {q(xs, .99):.3f} s,"
          f" over 3.2 s {sum(x > 3.2 for x in xs) / len(xs):.3f}")
