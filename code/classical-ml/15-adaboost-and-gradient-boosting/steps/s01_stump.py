import numpy as np


def stump(X, y, w):
    """Best one-question rule under weights w, labels y in {-1, +1}: (weighted error, column, threshold, sign).

    The rule predicts sign where x_j <= threshold, and -sign elsewhere."""
    best = (np.inf, None, None, None)
    total = w.sum()
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j], kind="stable")
        xs, ys, ws = X[order, j], y[order], w[order]
        plus_left = np.r_[0, np.cumsum(ws * (ys > 0))]  # weight of +1 rows at or left of each cut
        minus_left = np.r_[0, np.cumsum(ws * (ys < 0))]
        err_plus = minus_left + (ws * (ys > 0)).sum() - plus_left  # predict +1 on the left, -1 on the right
        valid = np.r_[True, xs[1:] != xs[:-1], True]
        cuts = np.r_[xs[0] - 1, (xs[1:] + xs[:-1]) / 2, xs[-1] + 1]
        for sign, err in ((1, err_plus), (-1, total - err_plus)):
            err = np.where(valid, err, np.inf)
            i = int(np.argmin(err))
            if err[i] < best[0]:
                best = (float(err[i] / total), j, float(cuts[i]), sign)
    return best


def predict_stump(rule, X):
    _, j, t, sign = rule
    return np.where(X[:, j] <= t, sign, -sign)


if __name__ == "__main__":
    X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    y = np.array([1, 1, -1, -1, 1])
    for w in (np.ones(5) / 5, np.array([0.1, 0.1, 0.1, 0.1, 0.6])):
        rule = stump(X, y, w)
        print(f"weights {w.round(2).tolist()}: x <= {rule[2]} gives {rule[3]:+d}, weighted error {rule[0]:.2f}")
