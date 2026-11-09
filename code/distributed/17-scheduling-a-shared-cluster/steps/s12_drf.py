"""A new file: two resources: dominant resource fairness on its paper's example, then a check of four properties."""
from itertools import product

from lab.schedsim import drf, drf_divisible

CAP, NAMES = (9, 18), ("CPUs", "GB")
DEMANDS = {"A": (1, 4), "B": (3, 1)}  # per task: A is memory-heavy, B CPU-heavy
tasks = drf(CAP, DEMANDS)


def held(user, n, demand=None):
    return [n * x for x in (demand or DEMANDS[user])]


def runs(have, demand, whole=True):
    """How many tasks of `demand` fit in the amounts `have`: whole tasks, or a fraction of one too."""
    return min(int(have[k] // demand[k]) if whole else have[k] / demand[k] for k in range(len(demand)))


for u in DEMANDS:
    use = held(u, tasks[u])
    print(f"{u}: {tasks[u]} tasks, {use[0]} {NAMES[0]} and {use[1]} {NAMES[1]}, "
          f"dominant share {max(use[k] / CAP[k] for k in range(2)):.3f}")
half = [c / len(DEMANDS) for c in CAP]
print("sharing incentive:", all(tasks[u] >= runs(half, d) for u, d in DEMANDS.items()),
      {u: runs(half, d) for u, d in DEMANDS.items()}, "tasks each on half of everything")
print("envy-free:", all(runs(held(v, tasks[v]), DEMANDS[u]) <= tasks[u] for u in DEMANDS for v in DEMANDS))
left = [CAP[k] - sum(held(u, tasks[u])[k] for u in DEMANDS) for k in range(2)]
print("Pareto efficient:", all(runs(left, d) == 0 for d in DEMANDS.values()), "left over:", left)
lies = list(product(range(1, 10), range(1, 19)))
best = max((runs(held("A", drf(CAP, {"A": lie, "B": DEMANDS["B"]})["A"], lie), DEMANDS["A"]), lie) for lie in lies)
print(f"strategy-proof for A, whole tasks: its best lie {best[1]} runs {best[0]} real tasks, {tasks['A']} honestly")
honest = drf_divisible(CAP, DEMANDS)["A"]
best = max((runs(held("A", drf_divisible(CAP, {"A": lie, "B": DEMANDS["B"]})["A"], lie), DEMANDS["A"], whole=False),
            lie) for lie in lies)
print(f"strategy-proof for A, divisible tasks: the best of {len(lies)} lies runs {best[0]:.2f}, {honest:.2f} honestly")
