"""Exercise 3: the unit of a test. Simulated suites where each wording of the refusal is refused on every prompt or on
none, with probability 0.4: the width of the 95% interval over prompts and over wordings, by number of wordings.

    python exercises/units.py
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from project import wilson  # noqa: E402

P, PROMPTS, SUITES = 0.4, 40, 200
rng = random.Random(0)
print("wordings  prompts  width over prompts  width over wordings  true spread of the rate")
for n in (2, 5, 10, 20, 50, 100):
    over_prompts, over_wordings, rates = [], [], []
    for _ in range(SUITES):
        w = [1.0 if rng.random() < P else 0.0 for _ in range(n)]
        k = int(sum(w)) * PROMPTS
        lo, hi = wilson(k, n * PROMPTS)
        boot = sorted(sum(rng.choices(w, k=n)) / n for _ in range(400))
        over_prompts.append(hi - lo)
        over_wordings.append(boot[389] - boot[10])
        rates.append(sum(w) / n)
    spread = sorted(rates)[194] - sorted(rates)[5]  # the central 95% of the rate across suites
    print(f"{n:>8} {n * PROMPTS:>8} {sum(over_prompts) / SUITES:>19.2f} {sum(over_wordings) / SUITES:>20.2f}"
          f" {spread:>24.2f}")
need = next(n for n in range(2, 1000) if 2 * 1.96 * (P * (1 - P) / n) ** 0.5 < 0.20)
print(f"wordings for a width under 0.20 at p = {P}: {need}")
