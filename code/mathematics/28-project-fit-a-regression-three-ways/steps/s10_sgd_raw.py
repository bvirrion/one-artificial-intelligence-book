"""Stage 6: the third fitter on raw Filip. Small steps, smaller steps."""
import numpy as np
from s02_sgd import fit_sgd
from s04_nist import load

certified, y, predictors = load("Filip")
x = np.vander(predictors[:, 0], 11, increasing=True)
print(f"largest curvature of the loss, 2 lambda_max(X^T X) / n = {2 * np.linalg.eigvalsh(x.T @ x)[-1] / len(y):.1e}")
for rate in (1e-6, 1e-9, 1e-12):
    record = []
    fit_sgd(x, y, rate=rate, epochs=5, record=record)
    print(f"rate {rate:.0e}: largest |B| after each pass", " ".join(f"{np.abs(b).max():.1e}" for b in record))
