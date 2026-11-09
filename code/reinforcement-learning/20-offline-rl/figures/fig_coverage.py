"""Return of the greedy policy against the log's coverage of the 76 pairs, for fitted Q, the behaviour constraint and
CQL (alpha 1): loggers of eps 0, 0.1, 0.3 and 1, logs of 10 to 200 episodes, 5 seeds each."""
from common import load, write_rows

ns = load("s06_coverage")
rows = []
for eps in (0.0, 0.1, 0.3, 1.0):
    for episodes in (10, 25, 50, 100, 200):
        for seed in range(5):
            coverage, returns = ns["sweep"](eps, episodes, seed)
            rows.append([eps, episodes, seed, coverage, *returns])
write_rows("coverage.csv", ["eps", "episodes", "seed", "coverage", "fitted", "constrained", "cql"], rows)
fails = [r for r in rows if r[4] < -8]
print(f"{len(rows)} logs; fitted Q fails on {len(fails)}, highest coverage among them {max(r[3] for r in fails):.3f}")
print(f"constrained fails on {sum(r[5] < -8 for r in rows)}, CQL on {sum(r[6] < -8 for r in rows)}")
print(f"fitted Q at full coverage: {sorted({r[4] for r in rows if r[3] == 1.0})}")
