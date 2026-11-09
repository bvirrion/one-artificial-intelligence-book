import numpy as np
from s01_curve import digits, fit
from s08_active import random_order, run
from s09_strategies import margin
from sklearn.model_selection import cross_val_score

if __name__ == "__main__":
    (Xp, yp), (Xt, yt) = digits()
    print("150 labels; 5-fold cross-validated accuracy on the labelled rows against accuracy on the test rows")
    for name, score in (("random", random_order), ("margin", margin)):
        cv, test = [], []
        for seed in range(10):
            rows = run(Xp, yp, Xt, yt, score, seed)[1]
            cv.append(cross_val_score(fit(Xp[rows], yp[rows]), Xp[rows], yp[rows], cv=5).mean())
            test.append(fit(Xp[rows], yp[rows]).score(Xt, yt))
        print(f"{name:7s} labels: cross-validated {np.mean(cv):.3f}, test {np.mean(test):.3f}")
