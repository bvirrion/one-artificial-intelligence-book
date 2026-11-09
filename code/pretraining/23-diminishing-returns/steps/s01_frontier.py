import math

from lab.scaling import GRIDS, budget_of, frontier, pool, run_point

rows = pool() + [run_point(p) for p in GRIDS["next"]]  # ch. 20's 18 runs
best = frontier(rows)
print(f"{'run':>8s}{'tokens':>12s}{'C = 6PD':>11s}{'held-out':>10s}{'doublings':>11s}{'per doubling':>14s}")
for before, r in zip([None] + best[:-1], best, strict=True):
    line = f"{r['name']:>8s}{r['tokens_seen']:12,}{budget_of(r):11.3g}{r['held_out']:10.4f}"
    if before is not None:
        n = math.log2(budget_of(r) / budget_of(before))
        line += f"{n:11.2f}{(before['held_out'] - r['held_out']) / n:14.3f}"
    print(line)
first, last = best[0], best[-1]
n = math.log2(budget_of(last) / budget_of(first))
print(f"{len(best)} of {len(rows)} runs on the frontier; over {n:.2f} doublings, "
      f"{(first['held_out'] - last['held_out']) / n:.3f} a doubling on average")
