"""Exercise 1: discovery by reading a random sample of the week: for samples of 10, 30 and
100 documents, 200 draws each, the kinds seen on average and the chance of seeing three rare
kinds."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from customer import MIX, week  # noqa: E402

kinds = [k for _, _, k in week()]
rng = random.Random(1)
for n in (10, 30, 100):
    draws = [set(rng.sample(kinds, n)) for _ in range(200)]
    rare = ", ".join(f"{k} {sum(k in d for d in draws) / 200:.2f}"
                     for k in ("pounds", "reply", "us_label"))
    seen = sum(map(len, draws)) / 200
    print(f"{n:3} documents: {seen:5.2f} of {len(MIX)} kinds; seen: {rare}")
