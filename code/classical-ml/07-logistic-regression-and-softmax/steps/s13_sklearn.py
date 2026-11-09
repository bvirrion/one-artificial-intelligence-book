import numpy as np
from s01_blobs import blobs
from s04_descent import descend
from s06_scale import standardise, table
from sklearn.linear_model import LogisticRegression

X, y = blobs()
w, b = descend(X, y, rate=0.5, steps=5000)
model = LogisticRegression(penalty=None, max_iter=5000, tol=1e-9).fit(X, y)
print(f"blobs: largest gap in a weight {np.abs(np.r_[w, b] - np.r_[model.coef_[0], model.intercept_]).max():.4f}")
X_raw, y, X_new_raw, y_new = table()
X, X_new = standardise(X_raw, X_new_raw)
w, b = descend(X, y, rate=0.5, steps=20000)
model = LogisticRegression(penalty=None, max_iter=20000, tol=1e-8).fit(X, y)
print(f"cancer: training accuracy, ours {np.mean((X @ w + b > 0) == y):.3f}, library {model.score(X, y):.3f}")
print(f"cancer: largest weight, ours {np.abs(w).max():.1f}, library {np.abs(model.coef_).max():.1f}")
ours = np.mean((X_new @ w + b > 0) == y_new)
print(f"cancer: test accuracy, ours {ours:.3f}, library {model.score(X_new, y_new):.3f}")
