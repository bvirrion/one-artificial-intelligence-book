import numpy as np


def fit_ridge(X, y, lam):
    """Minimise |y - b - X w|^2 + lam |w|^2; the intercept b is not penalised."""
    mx, my = X.mean(0), y.mean()
    Xc, yc = X - mx, y - my  # centred, the best b is 0: b drops out
    d = X.shape[1]
    # |A w - t|^2 with A = [Xc; sqrt(lam) I] and t = [yc; 0] is the ridge loss
    A = np.vstack([Xc, np.sqrt(lam) * np.eye(d)])
    t = np.concatenate([yc, np.zeros(d)])
    w, *_ = np.linalg.lstsq(A, t, rcond=None)
    return my - mx @ w, w
