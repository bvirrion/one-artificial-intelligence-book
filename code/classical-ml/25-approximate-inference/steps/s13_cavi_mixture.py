import numpy as np
from scipy.special import logsumexp

K, PRIOR_VAR = 7, 100.0  # Blei et al., section 3: unit-variance components, means drawn from N(0, sigma^2)
TRUE_MEANS = np.array([-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0])  # generated: seven groups, 4 apart


def make_data(n, seed):
    rng = np.random.default_rng(seed)
    return TRUE_MEANS[rng.integers(K, size=n)] + rng.normal(size=n)


def elbo(x, phi, m, s2):
    """Equation (21) of the paper, each expectation in closed form."""
    e_log_prior = (-0.5 * np.log(2 * np.pi * PRIOR_VAR) - (m**2 + s2) / (2 * PRIOR_VAR)).sum()
    e_log_c = -len(x) * np.log(K)
    e_log_x = (phi * (-0.5 * np.log(2 * np.pi) - (x[:, None] ** 2 - 2 * x[:, None] * m + m**2 + s2) / 2)).sum()
    entropy_c = -(phi * np.log(np.maximum(phi, 1e-300))).sum()
    entropy_mu = (0.5 * np.log(2 * np.pi * np.e * s2)).sum()
    return e_log_prior + e_log_c + e_log_x + entropy_c + entropy_mu


def cavi(x, held_out, seed, iterations=300):
    """Algorithm 2 of the paper; the ELBO and the held-out log predictive of equation (35) after each sweep."""
    rng = np.random.default_rng(seed)
    m, s2 = rng.normal(x.mean(), x.std(), K), np.ones(K)  # random means calibrated to the data, as in its Figure 2
    bounds, predictive = [], []
    for _ in range(iterations):
        log_phi = x[:, None] * m - (m**2 + s2) / 2  # equation (26)
        phi = np.exp(log_phi - logsumexp(log_phi, axis=1, keepdims=True))
        s2 = 1 / (1 / PRIOR_VAR + phi.sum(0))  # equation (34)
        m = (phi * x[:, None]).sum(0) * s2
        bounds.append(elbo(x, phi, m, s2))
        dens = -0.5 * np.log(2 * np.pi) - (held_out[:, None] - m) ** 2 / 2
        predictive.append((logsumexp(dens, axis=1) - np.log(K)).mean())
    return np.sort(m), np.array(bounds), np.array(predictive)


if __name__ == "__main__":
    x, held_out = make_data(1000, seed=0), make_data(500, seed=1)
    runs = [cavi(x, held_out, seed) for seed in range(10)]
    for seed, (_, bounds, predictive) in enumerate(runs):
        print(f"start {seed}: ELBO {bounds[-1]:8.1f}, fell {(np.diff(bounds) < -1e-9).sum()} times in 300 sweeps;"
              f" held-out log predictive {predictive[-1]:.4f}, fell {(np.diff(predictive) < -1e-6).sum():2d} times")
    finals = [r[1][-1] for r in runs]
    print(f"best start's means  {np.round(runs[int(np.argmax(finals))][0], 2)}")
    print(f"worst start's means {np.round(runs[int(np.argmin(finals))][0], 2)}")
