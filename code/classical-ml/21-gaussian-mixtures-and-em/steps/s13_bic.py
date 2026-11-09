import numpy as np
from sklearn.mixture import GaussianMixture

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = np.r_[rng.uniform([0, 0], [8, 1], (300, 2)), rng.uniform([0, 3], [8, 4], (300, 2))]  # two flat bands
    print("components   log-likelihood   BIC")
    for k in range(1, 9):
        model = GaussianMixture(k, n_init=5, random_state=0).fit(X)
        print(f"{k:10d} {model.score(X) * len(X):16.1f} {model.bic(X):8.1f}")
