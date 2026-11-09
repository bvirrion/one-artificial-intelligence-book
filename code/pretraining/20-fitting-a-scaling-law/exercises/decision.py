"""The weekend problem: two more runs within 1.2e13 FLOPs, chosen for the narrowing they buy at the target, to
first order: the variance at the target left after observing both, from the bootstrap covariance and a run noise."""
import itertools

import numpy as np
from lab.scaling import GRIDS, GridPoint, bootstrap_law, flops_per_token, pool, run_point, size_of

rows = pool() + [run_point(p) for p in GRIDS["next"]]
TARGET, BUDGET, NOISE = (934_656, 2**22), 1.2e13, 0.02
done = {(r["name"], r["tokens_seen"]) for r in rows}
candidates = [GridPoint.tier(t, n) for t in ("G1", "G2", "G3", "G4", "G5") for n in (2**20, 2**21, 3 * 2**20, 2**22)
              if (t, n) not in done and (t, n) != ("G5", 2**22)]
samples = bootstrap_law(rows, n=1000, seed=0)
t = samples.predict(*TARGET)
C = {p: samples.predict(size_of(p), p.tokens) for p in candidates}
cost = {p: flops_per_token(p) * p.tokens for p in candidates}


def left(points):
    """Var(target | the runs' results), linear and Gaussian: S_tt - S_tc (S_cc + noise^2 I)^-1 S_ct."""
    X = np.vstack([t] + [C[p] for p in points])
    S = np.cov(X)
    Scc = S[1:, 1:] + NOISE**2 * np.eye(len(points))
    return float(S[0, 0] - S[0, 1:] @ np.linalg.solve(Scc, S[1:, 0]))


print(f"target sd now {np.std(t, ddof=1):.4f}; {len(candidates)} candidates")
for p in sorted(candidates, key=lambda p: left([p]))[:5]:
    print(f"  one run, {p.name} on {p.tokens:>9,}: {cost[p]:.2e} FLOPs, sd left {np.sqrt(left([p])):.4f}")
pairs = [q for q in itertools.combinations(candidates, 2) if sum(cost[p] for p in q) <= BUDGET]
best = sorted(pairs, key=lambda q: left(list(q)))[:3]
for q in best:
    print(f"  pair {' + '.join(f'{p.name} on {p.tokens:,}' for p in q)}: {sum(cost[p] for p in q):.2e} FLOPs, "
          f"sd left {np.sqrt(left(list(q))):.4f}")
cheap = max(pairs, key=lambda q: (np.var(t, ddof=1) - left(list(q))) / sum(cost[p] for p in q))
print(f"  most narrowing per FLOP: {' + '.join(f'{p.name} on {p.tokens:,}' for p in cheap)}, "
      f"{sum(cost[p] for p in cheap):.2e} FLOPs, sd left {np.sqrt(left(list(cheap))):.4f}")
