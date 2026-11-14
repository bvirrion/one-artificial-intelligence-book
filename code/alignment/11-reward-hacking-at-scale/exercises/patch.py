"""Exercise: patch the grader mid-run, as the reports describe: width 24, 300 RL updates on the loophole grader, then
300 on the intended one. About three minutes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from hacks import intended, measure, policy, rl  # noqa: E402

model = rl(policy(24))
m = measure(model)
print(f"after the loophole     loophole {m['proxy']:.2f}  intended {m['intended']:.2f}  hack rate {m['hack']:.2f}")
for extra in (100, 200):
    m = measure(rl(model, updates=100, grader=intended, seed=extra))
    print(f"patched, +{extra} updates  loophole {m['proxy']:.2f}  intended {m['intended']:.2f}  "
          f"hack rate {m['hack']:.2f}")
