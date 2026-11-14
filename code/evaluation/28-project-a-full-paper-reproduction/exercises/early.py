"""Exercise 4: held-out accuracy when training accuracy first reaches 0.99, split by whether
the equation's mirror b + a is in training, for the five seeds of the main setting."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from grokking import first, run  # noqa: E402

print("seed  fit at  held-out  mirror in training  mirror held out")
for s in range(5):
    log = run(seed=s)
    i = log["step"].index(first(log, "train"))
    print(f"{s:>4}  {log['step'][i]:>6}  {log['test'][i]:.3f}     {log['mirrored'][i]:.3f}"
          f"               {log['unmirrored'][i]:.3f}")
