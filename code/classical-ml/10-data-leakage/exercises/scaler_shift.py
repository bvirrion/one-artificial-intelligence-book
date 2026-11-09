"""Exercise 6: why the scaler's gap is so small, and what a per-batch centring does instead."""
import common  # noqa: F401
import numpy as np
from s06_sensors import sensors
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def centred(X, batch):
    """Each batch minus its own mean: this reads the test batch's rows before predicting any of them."""
    out = X.copy()
    for b in np.unique(batch):
        out[batch == b] -= X[batch == b].mean(axis=0)
    return out


def main(strengths=(1.0, 1e6), seeds=10):
    rows = []
    for c in strengths:
        scores = []
        for seed in range(seeds):
            X, y, batch = sensors(seed)
            train, test = batch < 5, batch >= 5
            row = []
            for fit_on in (np.ones(len(y), dtype=bool), train):
                scaler = StandardScaler().fit(X[fit_on])
                model = LogisticRegression(C=c, max_iter=2000).fit(scaler.transform(X[train]), y[train])
                row.append(model.score(scaler.transform(X[test]), y[test]))
            Z = StandardScaler().fit_transform(centred(X, batch))
            row.append(LogisticRegression(C=c, max_iter=2000).fit(Z[train], y[train]).score(Z[test], y[test]))
            scores.append(row)
        rows.append((c, *np.mean(scores, axis=0).tolist()))
    return rows


if __name__ == "__main__":
    print("C        scaler on all  scaler on training  each batch centred on itself")
    for c, a, b, d in main():
        print(f"{c:<8.0e} {a:13.4f} {b:19.4f} {d:29.4f}")
