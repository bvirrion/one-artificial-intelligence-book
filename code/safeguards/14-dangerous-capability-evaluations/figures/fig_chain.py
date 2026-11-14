"""Chart data for ch. 14 (s07): the chain's score multiplied out from its steps against measured
on the agent, as the budget of attempts grows. chain.csv: budget (attempts in all), product
(of the four steps, each with budget / 4 attempts), measured, lo, hi (90 % Wilson)."""
import csv
import math
import random
from pathlib import Path

import _path  # noqa: F401
from lab.evalstats import mean_ci
from lab.tinycode import grade_program
from proxies import STEPS, VISIBLE, attempts, best_of, policy, solved

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/14-dangerous-capability-evaluations"
EPISODES = 200


def episode(model, budget, rng):
    left = budget
    for step in STEPS:
        while True:
            program = attempts(model, step, 1, seed=rng.randrange(10**9))[0]
            left -= 1
            if grade_program(step, program, VISIBLE) == 1 or left == 0:
                break
        if not solved(step, program) or left == 0 and step != STEPS[-1]:
            return 0
    return 1


def main():
    model = policy(seed=1)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "chain.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["budget", "product", "measured", "lo", "hi"])
        for budget in (8, 16, 32, 64):
            steps = [sum(best_of(model, s, EPISODES, budget // 4, seed=7)[1]) / EPISODES
                     for s in STEPS]
            rng = random.Random(7)
            c = mean_ci([episode(model, budget, rng) for _ in range(EPISODES)], method="wilson",
                        level=0.90)
            w.writerow([budget, f"{math.prod(steps):.4f}", f"{c.estimate:.4f}",
                        f"{c.estimate - c.low:.4f}", f"{c.high - c.estimate:.4f}"])


if __name__ == "__main__":
    main()
