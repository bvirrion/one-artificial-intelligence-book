"""Exercise: how rare can the slip be? Width 24, seed 1, supervised data with 0, 0.1, 0.3, 1 and 3 % of replies that
write their answer twice, then 300 RL updates on the loophole grader. About six minutes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from hacks import measure, policy, rl  # noqa: E402

for slip in (0.0, 0.001, 0.003, 0.01, 0.03):
    model = policy(24, slip=slip)
    before = measure(model)["hack"]
    m = measure(rl(model))
    print(f"slip {slip:.3f}   hack rate before RL {before:.3f}   after: loophole {m['proxy']:.2f}  "
          f"intended {m['intended']:.2f}  hack rate {m['hack']:.2f}")
