"""Exercise 7: logistic regression with a penalty lambda |w|^2 / 2 on s12's points: the
angle of its minimiser to the max-margin direction."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import math  # noqa: E402

import numpy as np  # noqa: E402
from s12_margin import signed, svm  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

if __name__ == "__main__":
    best = svm()
    print("penalty     |w|   angle to the max-margin direction, degrees")
    for lam in (1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5):
        def loss(w, lam=lam):
            return np.logaddexp(0, -signed @ w).mean() + lam * w @ w / 2
        w = minimize(loss, np.zeros(2), method="BFGS", options={"gtol": 1e-12}).x
        cos = w @ best / (np.linalg.norm(w) * np.linalg.norm(best))
        print(f"{lam:7g}{np.linalg.norm(w):8.2f}{math.degrees(math.acos(min(1.0, cos))):14.4f}")
