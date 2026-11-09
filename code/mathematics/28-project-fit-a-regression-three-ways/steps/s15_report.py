"""Stage 8: the table. Certified digits per fitter and problem, raw columns and rescaled ones."""
import numpy as np
from numpy.polynomial import Polynomial
from s01_fitters import digits, fit_normal, fit_svd
from s02_sgd import fit_sgd
from s04_nist import load
from s13_speed import fit_qr


def fit_lstsq(x, y):
    return np.linalg.lstsq(x, y, rcond=None)[0]


def fit_sgd_tuned(x, y):
    """One rule for every problem: minibatches of 4, half the largest stable rate, 200,000 steps."""
    top = np.linalg.eigvalsh(2 * x.T @ x / len(y))[-1]
    return fit_sgd(x, y, rate=0.5 / top, epochs=200_000 * 4 // len(y), batch=4)


rng = np.random.default_rng(3)
easy_x = np.column_stack([np.ones(1_000), rng.normal(size=(1_000, 4))])
easy_y = easy_x @ np.array([1.0, -2.0, 0.5, 3.0, -1.0]) + 0.1 * rng.normal(size=1_000)
problems = {"easy": (easy_x, easy_y, fit_lstsq(easy_x, easy_y), lambda b: b)}
certified, y, p = load("Longley")
mean, spread = p.mean(axis=0), p.std(axis=0)
problems["Longley"] = (np.column_stack([np.ones(16), p]), y, certified, lambda b: b)
problems["Longley scaled"] = (np.column_stack([np.ones(16), (p - mean) / spread]), y, certified,
                              lambda b: np.concatenate([[b[0] - (b[1:] / spread) @ mean], b[1:] / spread]))
certified, y, p = load("Filip")
m, s = p[:, 0].mean(), p[:, 0].std()
problems["Filip"] = (np.vander(p[:, 0], 11, increasing=True), y, certified, lambda b: b)
problems["Filip scaled"] = (np.vander((p[:, 0] - m) / s, 11, increasing=True), y, certified,
                            lambda b: Polynomial(b)(Polynomial([-m / s, 1 / s])).coef)

fitters = {"normal": fit_normal, "svd": fit_svd, "lstsq": fit_lstsq, "qr": fit_qr, "sgd": fit_sgd_tuned}


def table():
    """Digits for every fitter on every problem, translated back to the original columns first."""
    return {name: [digits(back(fit(x, y)), truth) for x, y, truth, back in problems.values()]
            for name, fit in fitters.items()}


if __name__ == "__main__":
    print(f"{'':>8}" + "".join(f"{name:>16}" for name in problems))
    for name, row in table().items():
        print(f"{name:>8}" + "".join(f"{d:>16.2f}" for d in row))
