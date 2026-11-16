"""Rollout training: the loss follows the stepper's own forecast for four steps, so the
training sees the errors it will make (cached). Both steppers by lead, then each run alone
for 100 days from 20 starts: does its weather keep the model's climate?"""
import numpy as np
import stepper

LEADS = (1, 4, 8, 12, 20, 28, 40)
test = stepper.test_runs()
steppers = {"one step": stepper.trained(unroll=1), "four steps": stepper.trained(unroll=4)}
print("lead (days)   " + "   ".join(f"{name:>10s}" for name in steppers))
runs = {name: stepper.forecast(stepper.as_function(model), test[0], LEADS)
        for name, model in steppers.items()}
for k, lead in enumerate(LEADS):
    print(f"{lead / 4:9.2f}   " + "   ".join(
        f"{np.sqrt(((r[k] - test[lead]) ** 2).mean()):10.2f}" for r in runs.values()))
for name, model in steppers.items():
    long = stepper.forecast(stepper.as_function(model), test[0, :20], range(201, 401))
    print(f"{name:10s} alone, days 50 to 100: mean {long.mean():.2f}, spread "
          f"{long.std():.2f} (the model's: 2.34, 3.64)")
