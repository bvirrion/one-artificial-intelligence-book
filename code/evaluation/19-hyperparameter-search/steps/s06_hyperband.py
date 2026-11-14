import math
from statistics import mean

from search import RUNGS, draws, expected_max, final, halving, pool


def hyperband(settings, eta=3):
    """Li and colleagues' brackets for R = 27 epochs: from the most aggressive start (many
    settings from one epoch) to plain random search (few settings, full budget)."""
    top = round(math.log(RUNGS[-1], eta))
    budget, picks, spent, used = (top + 1) * RUNGS[-1], [], 0, 0
    for s in range(top, -1, -1):
        n = math.ceil(budget / RUNGS[-1] * eta ** s / (s + 1))
        pick, cost = halving(settings[used:used + n], eta, rung=top - s)
        picks.append((s, n, cost, pick))
        spent += cost
        used += n
    return picks, spent


brackets, spent = hyperband(draws()[0])
for s, n, cost, pick in brackets:
    print(f"bracket {s}: {n:>2} settings, first rung at epoch {RUNGS[3 - s]:>2}, "
          f"{cost:>3} epochs, picks {100 * final(pick):.2f}")
picks = [max(final(b[3]) for b in hyperband(d)[0]) for d in draws()]
print(f"hyperband: {spent} epochs a search, picks {100 * mean(picks):.2f} on average "
      f"over 200 searches")
for s in range(4):
    each = [final(hyperband(d)[0][3 - s][3]) for d in draws()]
    print(f"  bracket {s} alone picks {100 * mean(each):.2f} on average")
scores = [final(c) for c in pool(method=False)]
need = next(n for n in range(1, 201) if expected_max(scores, n) >= mean(picks))
print(f"random search expects as much after {need} settings, {27 * need} epochs: "
      f"{27 * need / spent:.1f} times hyperband's")
