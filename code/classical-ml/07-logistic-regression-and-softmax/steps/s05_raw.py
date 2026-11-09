import numpy as np
from s02_loss import log_loss
from s03_gradient import gradient
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()
X, y = data.data, data.target
print("shape", X.shape, " largest column mean", round(X.mean(axis=0).max(), 1))
print("smallest column mean", round(X.mean(axis=0).min(), 4))
order = np.random.default_rng(0).permutation(len(y))
train, test = order[:400], order[400:]
w, b = np.zeros(X.shape[1]), 0.0
for step in range(1, 1001):
    g, gb = gradient(w, b, X[train], y[train])
    w, b = w - 0.5 * g, b - 0.5 * gb
    if step in (1, 10, 100, 1000):
        print(f"step {step:4d}  loss {log_loss(w, b, X[train], y[train]):.4f}")
