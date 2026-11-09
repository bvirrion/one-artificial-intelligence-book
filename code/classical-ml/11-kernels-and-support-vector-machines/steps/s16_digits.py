import numpy as np
from sklearn.datasets import load_digits
from sklearn.svm import SVC

X, y = load_digits(return_X_y=True)
order = np.random.default_rng(0).permutation(len(y))
train, test = order[:1200], order[1200:]
print("degree  errors  error rate  support vectors")
for degree in (1, 2, 3, 4, 6):
    model = SVC(kernel="poly", degree=degree, coef0=1.0, gamma=1 / 64, C=1.0).fit(X[train], y[train])
    wrong = int(np.sum(model.predict(X[test]) != y[test]))
    print(f"{degree:6d} {wrong:7d} {wrong / len(test):11.4f} {model.support_.size:16d}")
