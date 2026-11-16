"""Two forecasts that need no model: persistence (tomorrow as today) and climatology (the
long-run mean), on 100 test starts, by lead time."""
import numpy as np
import stepper

LEADS = (1, 4, 8, 12, 20, 28, 40)                       # steps of six hours
test = stepper.test_runs()
mean = stepper.training_runs().mean()


def rmse(forecast, lead):
    return np.sqrt(((forecast - test[lead]) ** 2).mean())


print("lead (days)   persistence   climatology")
for lead in LEADS:
    print(f"{lead / 4:9.2f}   {rmse(test[0], lead):11.2f}   {rmse(mean, lead):11.2f}")
