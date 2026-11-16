"""A learned stepper, trained one step at a time on 50 runs (cached): its one-step error,
then its forecasts made by applying it again and again, against the numerical model."""
import l96
import numpy as np
import stepper

LEADS = (1, 4, 8, 12, 20, 28, 40)
model = stepper.trained(unroll=1)
size = sum(p.numel() for p in model.parameters())
print(f"stepper: {size:,} parameters, {model.report['seconds'] / 60:.0f} min on one core")
test = stepper.test_runs()
learned = stepper.forecast(stepper.as_function(model), test[0], LEADS)
numerical = stepper.forecast(l96.coarse, test[0], LEADS)
print("lead (days)   learned   numerical   persistence")
for k, lead in enumerate(LEADS):
    err = [np.sqrt(((f - test[lead]) ** 2).mean())
           for f in (learned[k], numerical[k], test[0])]
    print(f"{lead / 4:9.2f}   {err[0]:7.2f}   {err[1]:9.2f}   {err[2]:11.2f}")
