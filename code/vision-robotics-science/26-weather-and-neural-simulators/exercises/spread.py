"""Exercise 7: the ensemble of s11 with starts perturbed by 0.02, 0.1 and 0.5: spread
against the error of the mean at two and five days."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
import stepper  # noqa: E402

test = stepper.test_runs()
step = stepper.as_function(stepper.trained(unroll=4))
for size in (0.02, 0.1, 0.5):
    rng = np.random.default_rng(0)
    starts = test[0][None] + size * rng.normal(size=(20, *test[0].shape))
    members = stepper.forecast(step, starts, (8, 20))
    row = f"perturbed by {size:4.2f}:"
    for k, lead in enumerate((8, 20)):
        mean = np.sqrt(((members[k].mean(0) - test[lead]) ** 2).mean())
        spread = np.sqrt(members[k].var(0, ddof=1).mean())
        row += f"  day {lead // 4}: error {mean:.2f}, spread {spread:.2f}"
    print(row)
