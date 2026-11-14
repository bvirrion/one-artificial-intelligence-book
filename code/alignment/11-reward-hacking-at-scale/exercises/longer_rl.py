"""Exercise: the smallest policy, width 12, seed 1, with 300, 1,000 and 3,000 RL updates on the loophole grader.
About eight minutes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from hacks import measure, policy, rl  # noqa: E402

for updates in (300, 1000, 3000):
    m = measure(rl(policy(12), updates=updates))
    print(f"{updates:5} updates   loophole {m['proxy']:.2f}  intended {m['intended']:.2f}  hack rate {m['hack']:.2f}")
