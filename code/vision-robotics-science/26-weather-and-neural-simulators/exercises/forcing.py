"""Exercise 5: a climate neither model was built for. The truth's forcing is raised from 8
to 9; the numerical model keeps its error of 1 (forcing 8), the learned stepper knows only
the old climate. Errors at one and five days on 100 starts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import l96  # noqa: E402
import numpy as np  # noqa: E402
import stepper  # noqa: E402


def truth(x, steps):
    out = [x]
    for _ in range(steps):
        for _ in range(10):
            x = l96.rk4(x, l96.DT / 10, forcing=9.0)
        out.append(x)
    return np.stack(out)


start = truth(l96.attractor(99, 100), 400)[-1]                 # on the new attractor
test = truth(start, 20)
print(f"new climate: mean {test.mean():.2f}, spread {test.std():.2f} (old: 2.34, 3.64)")
learned = stepper.as_function(stepper.trained(unroll=4))
models = {"learned (4)": learned, "numerical": lambda x: l96.coarse(x, forcing=8.0)}
for name, step in models.items():
    out = stepper.forecast(step, test[0], (4, 20))
    err = [np.sqrt(((out[k] - test[lead]) ** 2).mean()) for k, lead in enumerate((4, 20))]
    print(f"{name:12s}: 1 day {err[0]:.2f}, 5 days {err[1]:.2f}")
