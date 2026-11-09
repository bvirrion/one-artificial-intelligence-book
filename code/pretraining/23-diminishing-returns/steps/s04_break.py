import numpy as np
from lab.scaling import GRIDS, GridPoint, run_point
from scipy.optimize import least_squares

known = {(p.name, p.tokens): p for g in GRIDS.values() for p in g if p.seed == 1 and p.batch == 16
         and p.peak is None and p.warmup is None and p.corpus == "base"}  # a grid's cached run where there is one
D = np.array([2.0**k for k in range(16, 25)])  # G3 at nine lengths, 65,536 to 16,777,216 tokens
x = np.log(D)
L = np.array([run_point(known.get(("G3", int(n)), GridPoint.tier("G3", int(n))))["held_out"] for n in D])


def one(s, x):  # a + b x^-c, in log units for b and x
    return s[0] + np.exp(s[1] - s[2] * x)


def broken(s, x):  # Caballero et al.'s form with one break at ln d = s[4], of sharpness f = s[5]
    return s[0] + np.exp(s[1] - s[2] * x) * (1 + np.exp((x - s[4]) / s[5])) ** (-s[3] * s[5])


FORMS = {"one slope": (one, [1.0, 2.0, 0.2], ([0, -10, 0], [4, 30, 3])),
         "one break": (broken, [1.0, 2.0, 0.1, 0.3, 13.0, 0.5], ([0, -10, -1, -3, 9, 0.05], [4, 30, 3, 3, 18, 3]))}


def fit(form, x, y):
    f, start, bounds = FORMS[form]
    return least_squares(lambda s: f(s, x) - y, start, bounds=bounds).x


print(f"{'form':>10s}{'rmse':>8s}{'left out':>10s}{'from 2^21:':>11s}{'2^22':>7s}{'2^23':>8s}{'2^24':>8s}"
      f"{'floor, to 2^21 / all':>22s}")
for form, (f, _, _) in FORMS.items():
    s = fit(form, x, L)
    rmse = np.sqrt(np.mean((f(s, x) - L) ** 2))
    loo = np.sqrt(np.mean([(f(fit(form, np.delete(x, i), np.delete(L, i)), x[i]) - L[i]) ** 2
                           for i in range(len(x))]))
    early = fit(form, x[:6], L[:6])  # fitted up to 2^21, then asked for the three longer runs
    ahead = "".join(f"{f(early, xi) - Li:+8.3f}" for xi, Li in zip(x[6:], L[6:], strict=True))
    print(f"{form:>10s}{rmse:8.4f}{loo:10.4f}{'':>10s}{ahead}{early[0]:15.2f} / {s[0]:.2f}"
          + (f"; break at {np.exp(s[4]):,.0f} tokens" if form == "one break" else ""))
print("measured: " + ", ".join(f"{v:.3f}" for v in L) + " at 2^16 to 2^24 tokens")
