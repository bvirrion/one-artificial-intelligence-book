import numpy as np
from s05_gmm import groups
from s08_underflow import log_e_step
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score


def shared_variance_em(X, mu, var, iters=100):
    """EM with equal weights and one fixed variance var * I shared by all components: only the means move."""
    k = len(mu)
    for _ in range(iters):
        r, _ = log_e_step(X, np.full(k, 1 / k), mu, np.array([var * np.eye(X.shape[1])] * k))
        mu = (r.T @ X) / r.sum(0)[:, None]
    return mu, r


if __name__ == "__main__":
    X, _ = groups()
    start = X[[0, 1, 2]]
    hard = KMeans(3, init=start, n_init=1).fit(X).labels_
    print("shared variance   mean largest responsibility   agreement with k-means from the same start (ARI)")
    for var in (4.0, 1.0, 0.1, 0.01):
        mu, r = shared_variance_em(X, start, var)
        print(f"{var:15g} {r.max(1).mean():22.3f} {adjusted_rand_score(hard, r.argmax(1)):30.3f}")
