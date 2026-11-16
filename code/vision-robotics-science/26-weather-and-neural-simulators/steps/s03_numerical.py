"""A numerical forecast model: the same equations, stepped by forward Euler in thirds of a
step instead of the truth's fourth-order Runge-Kutta in tenths, and with the forcing
misjudged as 7, not 8. A stand-in for an operational model's coarse grid and imperfect
physics."""
import l96
import numpy as np
import stepper

LEADS = (1, 4, 8, 12, 20, 28, 40)
test = stepper.test_runs()
mean = stepper.training_runs().mean()
model = stepper.forecast(l96.coarse, test[0], LEADS)
print("lead (days)   numerical   persistence   climatology")
for k, lead in enumerate(LEADS):
    err = [np.sqrt(((f - test[lead]) ** 2).mean()) for f in (model[k], test[0], mean)]
    print(f"{lead / 4:9.2f}   {err[0]:9.2f}   {err[1]:11.2f}   {err[2]:11.2f}")
