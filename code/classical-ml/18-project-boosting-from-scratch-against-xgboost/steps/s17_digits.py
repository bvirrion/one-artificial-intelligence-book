import numpy as np
import xgboost as xgb
from s15_network import network
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)  # bundled: 1 797 images of 8 by 8 pixels, ten classes
order = np.random.default_rng(0).permutation(len(y))
Xa, Xb, ya, yb = X[order[:1200]], X[order[1200:]], y[order[:1200]], y[order[1200:]]
for name in ("network", "boosted trees"):
    accuracy = []
    for seed in range(3):
        if name == "network":
            p = network(Xa, ya, Xb, classes=10, seed=seed)
        else:
            p = xgb.XGBClassifier(n_estimators=200, n_jobs=1, random_state=seed).fit(Xa, ya).predict_proba(Xb)
        accuracy.append(np.mean(p.argmax(1) == yb))
    print(f"{name:14s} test accuracy on 597 images, 3 seeds: {np.mean(accuracy):.4f}"
          f" ({min(accuracy):.4f}-{max(accuracy):.4f})")
