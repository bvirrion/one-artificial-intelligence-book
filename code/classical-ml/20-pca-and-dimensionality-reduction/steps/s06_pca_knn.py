import numpy as np
from s01_pca import pca
from sklearn.datasets import load_digits
from sklearn.neighbors import KNeighborsClassifier

X, y = load_digits(return_X_y=True)
order = np.random.default_rng(0).permutation(len(y))
Xa, Xb, ya, yb = X[order[:1200]], X[order[1200:]], y[order[:1200]], y[order[1200:]]
mean, S, Vt = pca(Xa)  # fitted on the training rows only, as in chapter 10
print("components  test accuracy of 5 nearest neighbours")
for k in (2, 5, 10, 20, 30, 64):
    Za, Zb = (Xa - mean) @ Vt[:k].T, (Xb - mean) @ Vt[:k].T
    accuracy = KNeighborsClassifier(5).fit(Za, ya).score(Zb, yb)
    print(f"{k:10d}  {accuracy:.4f}")
