"""Exercise 3: a Gaussian process told the same point twice, with two different scores."""
import numpy as np

PRIOR_SD, PRIOR_MEAN, SCORES = 0.01, 0.90, np.array([0.900, 0.910])


def posterior(noise_sd):
    """Mean and sd at the point, from both copies; None when the Gram matrix cannot be factored."""
    K = PRIOR_SD**2 * np.ones((2, 2)) + noise_sd**2 * np.eye(2)
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return None
    k = PRIOR_SD**2 * np.ones(2)
    w = np.linalg.solve(L, k)
    mean = PRIOR_MEAN + w @ np.linalg.solve(L, SCORES - PRIOR_MEAN)
    return round(float(mean), 5), round(float(np.sqrt(PRIOR_SD**2 - w @ w)), 5)


if __name__ == "__main__":
    for noise_sd in (0.0, 0.001, 0.01):
        print(f"noise sd {noise_sd}: {posterior(noise_sd)}")
