"""Exercise 7: the one run at the papers' width, 128, against seed 0 at width 64."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from grokking import first, run  # noqa: E402

for d in (64, 128):
    log = run(d=d)
    print(f"width {d}: training 0.99 at {first(log, 'train')}, held-out 0.5 at "
          f"{first(log, 'test', 0.5)}, 0.99 at {first(log, 'test')}, "
          f"held-out at the fit {log['test'][log['step'].index(first(log, 'train'))]:.3f}")
