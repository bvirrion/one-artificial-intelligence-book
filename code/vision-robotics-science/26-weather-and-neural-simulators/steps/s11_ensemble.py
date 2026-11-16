"""An ensemble: 20 forecasts by the rollout-trained stepper from starts perturbed by 0.1,
standing for an uncertain analysis, on 100 test cases. The ensemble mean's error, one
member's, and the spread of the members, by lead. A calibrated ensemble's spread matches
the error of its mean."""
import numpy as np
import stepper

LEADS = (4, 8, 12, 20, 28, 40)
test = stepper.test_runs()
rng = np.random.default_rng(0)
starts = test[0][None] + 0.1 * rng.normal(size=(20, *test[0].shape))
members = stepper.forecast(stepper.as_function(stepper.trained(unroll=4)), starts, LEADS)
print("lead (days)   one member   ensemble mean   spread")
for k, lead in enumerate(LEADS):
    one = np.sqrt(((members[k, 0] - test[lead]) ** 2).mean())
    mean = np.sqrt(((members[k].mean(0) - test[lead]) ** 2).mean())
    spread = np.sqrt(members[k].var(0, ddof=1).mean())
    print(f"{lead / 4:9.0f}   {one:10.2f}   {mean:13.2f}   {spread:6.2f}")
