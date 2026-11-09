import time

import lightgbm as lgb
import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score

print("rows     strategy   seconds (mean of 3 seeds)   test AUC, mean and spread")
for n in (20000, 100000):
    # Generated: twenty columns, eight of them informative.
    X, y = make_classification(n_samples=2 * n, n_features=20, n_informative=8, flip_y=0.05, random_state=0)
    for strategy in ("bagging", "goss"):
        seconds, aucs = [], []
        for seed in range(3):
            model = lgb.LGBMClassifier(n_estimators=200, data_sample_strategy=strategy, n_jobs=1,
                                       random_state=seed, verbose=-1)
            start = time.perf_counter()
            model.fit(X[:n], y[:n])
            seconds.append(time.perf_counter() - start)
            aucs.append(roc_auc_score(y[n:], model.predict_proba(X[n:])[:, 1]))
        print(f"{n:6d} {strategy:>10s} {np.mean(seconds):16.2f} {np.mean(aucs):24.4f} {np.std(aucs):7.4f}")
