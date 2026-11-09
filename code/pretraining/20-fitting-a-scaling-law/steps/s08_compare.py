import numpy as np
from lab.scaling import fit_best, loo_error, pool

rows = pool()
TARGET = (934_656, 2**22)


def fixed(rows, a=0.3478, b=0.3658):
    """The floor form with the exponents fixed at Besiroglu and colleagues' values: E, A and B by linear least
    squares. Returns the fit's prediction function and its rmse."""
    X = np.array([[1.0, r["parameters"] ** -a, r["tokens_seen"] ** -b] for r in rows])
    coef = np.linalg.lstsq(X, [r["held_out"] for r in rows], rcond=None)[0]
    def predict(P, D):
        return coef @ [1.0, P**-a, D**-b]
    return predict, float(np.sqrt(np.mean((X @ coef - [r["held_out"] for r in rows]) ** 2)))


def loo_fixed(rows):
    return float(np.sqrt(np.mean([(fixed(rows[:i] + rows[i + 1:])[0](r["parameters"], r["tokens_seen"])
                                    - r["held_out"]) ** 2 for i, r in enumerate(rows)])))


print(f"{'form':22s}{'parameters':>11s}{'in-sample':>11s}{'left out':>10s}{'target':>8s}")
for form, k in (("line", 3), ("kaplan", 4), ("hoffmann", 5)):
    law = fit_best(rows, form)
    print(f"{form:22s}{k:11d}{law.rmse:11.4f}{loo_error(rows, form):10.4f}{law.predict(*TARGET):8.3f}")
predict, rmse = fixed(rows)
print(f"{'floor, fixed a and b':22s}{3:11d}{rmse:11.4f}{loo_fixed(rows):10.4f}{predict(*TARGET):8.3f}")
