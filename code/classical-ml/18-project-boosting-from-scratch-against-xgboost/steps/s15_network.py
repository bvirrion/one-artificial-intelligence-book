import time

import numpy as np
import torch
import xgboost as xgb
from s02_binner_fixed import table
from s09_stop_in_folds import BEST
from sklearn.metrics import roc_auc_score

torch.set_num_threads(1)


def standardise(Xa, Xb):
    """Missing values to the training median, then each column to mean 0 and spread 1 on the training rows."""
    median = np.nanmedian(Xa, axis=0)
    Xa, Xb = np.where(np.isnan(Xa), median, Xa), np.where(np.isnan(Xb), median, Xb)
    mean, std = Xa.mean(0), Xa.std(0)
    std[std == 0] = 1.0  # a column that never varies stays at zero instead of dividing by zero
    return (Xa - mean) / std, (Xb - mean) / std


def network(Xa, ya, Xb, classes=2, epochs=60, seed=0):
    """Two hidden layers of 128 units, trained with Adam on minibatches of 64; returns test scores."""
    torch.manual_seed(seed)
    Xa, Xb = standardise(Xa, Xb)
    model = torch.nn.Sequential(torch.nn.Linear(Xa.shape[1], 128), torch.nn.ReLU(), torch.nn.Linear(128, 128),
                                torch.nn.ReLU(), torch.nn.Linear(128, classes))
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    A, t = torch.tensor(Xa, dtype=torch.float32), torch.tensor(ya, dtype=torch.long)
    for _ in range(epochs):
        for batch in torch.randperm(len(t)).split(64):
            optimiser.zero_grad()
            torch.nn.functional.cross_entropy(model(A[batch]), t[batch]).backward()
            optimiser.step()
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(Xb, dtype=torch.float32)), 1).numpy()


def trees(Xa, ya, Xb, rounds=94, seed=0):
    model = xgb.XGBClassifier(n_estimators=rounds, n_jobs=1, random_state=seed, **BEST).fit(Xa, ya)
    return model.predict_proba(Xb)


if __name__ == "__main__":
    X, y = table()
    Xa, Xb, ya, yb = X[:4000], X[4000:], y[:4000], y[4000:]
    for name, fit in (("network", network), ("boosted trees", trees)):
        start = time.perf_counter()
        p = fit(Xa, ya, Xb)[:, 1]
        print(f"{name:14s} test AUC {roc_auc_score(yb, p):.4f}  ({time.perf_counter() - start:.1f} s)")
