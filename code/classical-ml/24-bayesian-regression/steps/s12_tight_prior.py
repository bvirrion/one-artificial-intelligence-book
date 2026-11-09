import numpy as np
from s05_predictive import NOISE, TRUE_W, features, make_data

if __name__ == "__main__":
    prior_mean, prior_sd = np.zeros(2), 0.01  # sure of itself, and wrong: the truth is (1, 0.2)
    print(f"truth {TRUE_W}; prior mean {prior_mean}, prior sd {prior_sd}")
    for n in (5, 50, 500, 5000, 50000):
        x, y = make_data(n)
        Phi = features(x)
        cov = np.linalg.inv(np.eye(2) / prior_sd**2 + Phi.T @ Phi / NOISE**2)
        mean = cov @ (prior_mean / prior_sd**2 + Phi.T @ y / NOISE**2)
        print(f"{n:6d} points: posterior mean {np.round(mean, 3)}, sd {np.round(np.sqrt(np.diag(cov)), 3)}")
