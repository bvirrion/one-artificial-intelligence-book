"""Skill against climatology, 1 - MSE / MSE of the climatology forecast, for every forecast
out to 15 days. Above zero a forecast beats the long-run mean; below, it does worse."""
import l96
import numpy as np
import stepper

LEADS = (4, 8, 12, 20, 28, 40, 48, 60)
test = stepper.test_runs(steps=60)
mean = stepper.training_runs().mean()
forecasts = {"persistence": np.stack([test[0]] * len(LEADS)),
             "numerical": stepper.forecast(l96.coarse, test[0], LEADS)}
for unroll in (1, 4):
    step = stepper.as_function(stepper.trained(unroll=unroll))
    forecasts[f"learned ({unroll})"] = stepper.forecast(step, test[0], LEADS)
print("lead (days)" + "".join(f"{name:>14s}" for name in forecasts))
for k, lead in enumerate(LEADS):
    clim = ((mean - test[lead]) ** 2).mean()
    skill = [1 - ((f[k] - test[lead]) ** 2).mean() / clim for f in forecasts.values()]
    print(f"{lead / 4:11.0f}" + "".join(f"{s:14.2f}" for s in skill))
