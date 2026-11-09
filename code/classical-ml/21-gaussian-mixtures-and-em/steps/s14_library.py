import numpy as np
from s05_gmm import fit, groups
from sklearn.mixture import GaussianMixture

if __name__ == "__main__":
    X, _ = groups()
    (w, mu, cov), r, history = fit(X, 3, floor=1e-6)
    model = GaussianMixture(3, n_init=10, tol=1e-8, random_state=0).fit(X)  # reg_covar=1e-6 by default
    order, theirs = np.argsort(mu[:, 0]), np.argsort(model.means_[:, 0])
    print(f"log-likelihood: ours {history[-1]:.4f}, scikit-learn {model.score(X) * len(X):.4f}")
    print(f"largest difference in the means {np.abs(mu[order] - model.means_[theirs]).max():.1e},"
          f" in the weights {np.abs(w[order] - model.weights_[theirs]).max():.1e}")
