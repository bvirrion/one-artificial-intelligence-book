"""Exercise 4: steppers trained with rollouts of 1, 2, 4 and 8 steps, 8,000 updates each
(cached): error at one, five and ten days, and the training time on one core."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import numpy as np  # noqa: E402
import stepper  # noqa: E402

LEADS = (4, 20, 40)
test = stepper.test_runs()
print("rollout   1 day   5 days   10 days   minutes")
for unroll in (1, 2, 4, 8):
    model = stepper.trained(unroll=unroll)
    out = stepper.forecast(stepper.as_function(model), test[0], LEADS)
    err = [np.sqrt(((out[k] - test[lead]) ** 2).mean()) for k, lead in enumerate(LEADS)]
    print(f"{unroll:7d}   {err[0]:5.2f}   {err[1]:6.2f}   {err[2]:7.2f}   "
          f"{model.report['seconds'] / 60:7.1f}")
