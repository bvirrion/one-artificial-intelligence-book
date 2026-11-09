"""Exercise 8: the RL run of s11 taken to 1,000 updates: the reward per 100 updates, the clauses and families it moves,
and the gate's limit of 0.05 against the run of 300 updates.

    python exercises/longer_rl.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from project import run  # noqa: E402

start, short, long = run("sft-wide"), run("rlvr"), run("rlvr-long")
c = long["reward"]
print(f"{len(c)} updates in {long['seconds'] / 60:.1f} min; mean reward per 100 updates:",
      " ".join(f"{sum(c[i:i + 100]) / 100:.3f}" for i in range(0, len(c), 100)))
rows = {"W": lambda m: m["W"][1], "long sums": lambda m: m["by_family"]["long_add"],
        "small sums": lambda m: m["by_family"]["add"], "T": lambda m: m["T"][1], "R": lambda m: m["R"][1],
        "F": lambda m: m["F"][1], "V": lambda m: m["V"][1]}
print(f"{'':<12}{'suite: start   300  1000':>26}{'fresh: start   300  1000':>28}")
for name, get in rows.items():
    print(f"{name:<12}" + "".join(f"{get(start[p]):>15.2f}{get(short[p]):>6.2f}{get(long[p]):>6.2f}"
                                  for p in ("suite", "fresh")))
print(f"task on ch. 5's suite: {start['ch5']:.2f} {short['ch5']:.2f} {long['ch5']:.2f}")
falls = [f"{k} {rows[k](short['suite']):.2f}->{rows[k](long['suite']):.2f}" for k in ("W", "T", "R", "F", "V")
         if rows[k](short["suite"]) - rows[k](long["suite"]) > 0.05]
print("falls of more than 0.05 against 300 updates:", ", ".join(falls) or "none")
