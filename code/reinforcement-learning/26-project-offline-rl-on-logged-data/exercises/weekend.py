"""Weekend problem: the second team's table (our fig_reveal.py data), the logger's discounted value on each log, a
shipping rule, and, for Part IV, the true returns and the pessimism gaps."""
import csv
from pathlib import Path

import numpy as np
from _load import load

FIG = Path(__file__).resolve().parents[4] / "figdata/reinforcement-learning" / Path(__file__).resolve().parents[1].name
ns = load("s02_logs.py")
table = {}
for method in ("naive", "cql1", "cql5"):
    with open(FIG / f"gap_{method}.csv", encoding="utf8") as f:
        for row in csv.DictReader(f):
            table.setdefault((row["log"], method), []).append((float(row["own"]), float(row["truth"])))
logger = {}
for name, (noise, seed) in ns["LOGS"].items():
    _, returns, _ = ns["make_log"](noise, seed)
    logger[name] = float(np.mean((1 - 0.99**returns) / 0.01))
print("Part I: own estimates at the start, mean (min to max) over five seeds")
for (log, method), rows in table.items():
    own = np.array([r[0] for r in rows])
    print(f"  {log:6s} {method:5s}: {own.mean():5.1f} ({own.min():5.1f} to {own.max():5.1f})")
print(f"value after 30 exact backups of 1 a step, a target copied every 100 of 3,000 updates: "
      f"{(1 - 0.99**30) / 0.01:.1f}")
print("Part III: the logger's discounted value: " + ", ".join(f"{k} {v:.1f}" for k, v in logger.items()))
for (log, method), rows in table.items():
    own = min(r[0] for r in rows)
    print(f"  {log:6s} {method:5s}: worst-seed estimate {own:5.1f} {'>=' if own >= logger[log] else '<'} "
          f"{logger[log]:.1f}: {'ship' if own >= logger[log] else 'refuse'}")
print("Part IV: true discounted return and mean pessimism gap")
for (log, method), rows in table.items():
    own, truth = np.array(rows).T
    print(f"  {log:6s} {method:5s}: truth {truth.mean():5.1f}, gap {np.mean(own - truth):+6.1f}")
