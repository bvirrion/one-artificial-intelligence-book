"""The acceptance test as code, run on the fitters and on two broken set-ups."""
import numpy as np
from s01_fitters import digits, fit_normal, fit_svd
from s02_sgd import fit_sgd
from s04_nist import load
from s13_speed import fit_qr


def accept(exact=fit_svd, rescue=fit_qr, year_from=0.0):
    rng = np.random.default_rng(3)
    x = np.column_stack([np.ones(1_000), rng.normal(size=(1_000, 4))])
    y = x @ np.array([1.0, -2.0, 0.5, 3.0, -1.0]) + 0.1 * rng.normal(size=1_000)
    reference = np.linalg.lstsq(x, y, rcond=None)[0]
    assert digits(fit_normal(x, y), reference) > 10, "(1) easy: normal equations disagree with lstsq"
    assert digits(exact(x, y), reference) > 10, "(1) easy: exact fitter disagrees with lstsq"
    assert digits(fit_sgd(x, y, rate=0.01, epochs=50, batch=50), reference) > 3, "(1) easy: sgd above 1e-3"
    certified, y, p = load("Longley")
    x = np.column_stack([np.ones(len(y)), p[:, :5], p[:, 5] - year_from])
    longley = digits(exact(x, y), certified), digits(fit_normal(x, y), certified)
    assert longley[0] >= 9, "(2) Longley: exact fitter below 9 certified digits"
    certified, y, p = load("Filip")
    filip = digits(rescue(np.vander(p[:, 0], 11, increasing=True), y), certified)
    assert filip >= 7, "(3) Filip: rescue below 7 certified digits"
    return longley, filip


(svd_digits, normal_digits), qr_digits = accept()
print(f"Longley: svd {svd_digits:.2f} digits, normal {normal_digits:.2f}; Filip: qr {qr_digits:.2f}")
print("all acceptance checks pass")
mutants = {"rescue = lstsq, default rcond": {"rescue": lambda x, y: np.linalg.lstsq(x, y, rcond=None)[0]},
           "year counted from 1900": {"year_from": 1900.0}}
for label, change in mutants.items():
    try:
        accept(**change)
        print(f"{label}: passes, so the test is too weak")
    except AssertionError as error:
        print(f"{label}: fails {error}")
