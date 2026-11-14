"""Exercise 5: the audit budget at 1, 2 and 5 percent of tasks. Worst-case safety (3 rules x 9
attack rates, 5,000 games) of upfront auditing and of trusted monitoring. About two minutes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from control import RULES, Pool, play, threshold  # noqa: E402

P = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
pool, calib = Pool(), Pool(seed=8)
print("budget   upfront auditing   trusted monitoring")
for budget in (0.01, 0.02, 0.05):
    audit = threshold(calib, budget)
    up = min(play(pool, p, r, upfront=True, games=5000, budget=budget)[0]
             for r in RULES for p in P)
    tm = min(play(pool, p, r, audit=audit, games=5000, budget=budget)[0]
             for r in RULES for p in P)
    print(f"{budget:6.0%} {up:18.3f} {tm:20.3f}")
