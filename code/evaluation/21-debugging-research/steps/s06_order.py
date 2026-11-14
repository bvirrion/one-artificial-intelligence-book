import itertools
from statistics import mean

from checklist import CHECKS, COST
from trial import BUGS, pipeline

catches = {b: {c for c, f in CHECKS.items() if f(pipeline(b))} for b in BUGS}


def cost(order):
    """Runs spent until the first alarm, on average over the six bugs, equally likely."""
    spent = []
    for bug in BUGS:
        total = 0
        for check in order:
            total += COST[check]
            if check in catches[bug]:
                break
        spent.append(total)
    return mean(spent)


costs = sorted(cost(o) for o in itertools.permutations(CHECKS))
print(f"{len(costs)} orders: best {costs[0]:.2f} runs, median {costs[len(costs) // 2]:.2f}, "
      f"worst {costs[-1]:.2f}")
print(f"as listed {cost(list(CHECKS)):.2f}; cheapest first "
      f"{cost(sorted(CHECKS, key=COST.get)):.2f}")
