import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


def campaign(seed=0, rows=20000):
    """A generated telephone campaign. We plant the leak: the length of the call, known once it ends."""
    rng = np.random.default_rng(seed)
    age, balance, contacts = rng.integers(18, 80, rows), rng.lognormal(6, 1, rows), rng.poisson(2, rows)
    logit = -2.6 + 0.02 * np.abs(age - 45) + 0.25 * np.log(balance) - 1.2 + -0.25 * contacts
    y = (rng.random(rows) < 1 / (1 + np.exp(-logit))).astype(int)
    duration = rng.lognormal(5 + 1.4 * y, 0.6)  # those who say yes stay on the line
    return np.c_[age, balance, contacts], duration, y


def auc(X, y, cut):
    model = HistGradientBoostingClassifier(random_state=0).fit(X[:cut], y[:cut])
    return roc_auc_score(y[cut:], model.predict_proba(X[cut:])[:, 1])


if __name__ == "__main__":
    X, duration, y = campaign()
    cut = 3 * len(y) // 4
    print(f"share of yes {y.mean():.3f}")
    print(f"without the call length AUC {auc(X, y, cut):.3f}")
    print(f"with the call length    AUC {auc(np.c_[X, duration], y, cut):.3f}")
