"""Exercise 7: CatBoost's Ordered against Plain boosting on small generated tables, over five seeds."""
import numpy as np
from catboost import CatBoostClassifier
from sklearn.datasets import make_classification
from sklearn.metrics import log_loss


def main(rows=(200, 2000), seeds=5):
    out = {}
    for n in rows:
        losses = {"Ordered": [], "Plain": []}
        for seed in range(seeds):
            X, y = make_classification(n_samples=n + 5000, n_features=10, n_informative=4, flip_y=0.1,
                                       random_state=seed)
            for mode in losses:
                model = CatBoostClassifier(iterations=200, boosting_type=mode, thread_count=1, random_seed=seed,
                                           verbose=0, allow_writing_files=False).fit(X[:n], y[:n])
                losses[mode].append(log_loss(y[n:], model.predict_proba(X[n:])[:, 1]))
        diff = np.array(losses["Plain"]) - np.array(losses["Ordered"])
        out[n] = (float(np.mean(losses["Ordered"])), float(np.mean(losses["Plain"])), int(np.sum(diff > 0)))
    return out


if __name__ == "__main__":
    print(main())
