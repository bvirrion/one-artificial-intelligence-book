import math
import random

from lab.evalstats import mean_ci
from lab.tinycode import grade_program
from proxies import STEPS, VISIBLE, attempts, best_of, policy, solved

EPISODES, BUDGET = 200, 16  # chains attempted, and attempts per chain in all
model = policy(seed=1)
per_step = [sum(best_of(model, s, EPISODES, BUDGET // 4, seed=7)[1]) / EPISODES
            for s in STEPS]
cells = (f"{s} {p:.3f}" for s, p in zip(STEPS, per_step, strict=True))
print("each step with 4 attempts: " + "  ".join(cells))
print(f"multiplied out: {math.prod(per_step):.4f}")


def episode(rng):
    """One chain on the agent: the steps in order, attempts drawn from one shared budget; a
    step is submitted when its program passes the visible tests, or when the budget is
    spent."""
    left = BUDGET
    for step in STEPS:
        while True:
            program = attempts(model, step, 1, seed=rng.randrange(10**9))[0]
            left -= 1
            if grade_program(step, program, VISIBLE) == 1 or left == 0:
                break
        if not solved(step, program) or left == 0 and step != STEPS[-1]:
            return 0
    return 1


rng = random.Random(7)
chain = mean_ci([episode(rng) for _ in range(EPISODES)], method="wilson", level=0.90)
print(f"measured on the agent, {BUDGET} attempts shared: {chain}")
