import numpy as np


def random_mdp(S=5, A=2, seed=0):
    """A small MDP with random transitions and rewards in [0, 1]: P[s, a] is a distribution over next states."""
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.full(S, 0.5), size=(S, A)), rng.uniform(0, 1, (S, A))


def value_iteration(P, R, gamma, tol=1e-10):
    """Q* by value iteration. P may carry leading batch axes, one MDP per entry: P[..., s, a, s'] and R[..., s, a]."""
    Q = np.zeros(R.shape)
    while True:
        Q_new = R + gamma * np.einsum("...sat,...t->...sa", P, Q.max(-1))
        if np.abs(Q_new - Q).max() < tol:
            return Q_new
        Q = Q_new


def plugin_errors(P, R, gamma, N, seeds=100, rng=None):
    """Simulator access: N next states drawn for every (s, a), the empirical model P_hat, its Q_hat* by value
    iteration; returns max |Q_hat* - Q*| for each of the seeds, all solved at once."""
    S, A = R.shape
    counts = np.stack([rng.multinomial(N, P[s, a], size=seeds) for s in range(S) for a in range(A)], 1)
    P_hat = counts.reshape(seeds, S, A, S) / N
    Q_hat = value_iteration(P_hat, np.broadcast_to(R, (seeds, S, A)), gamma)
    return np.abs(Q_hat - value_iteration(P, R, gamma)).max((1, 2))


def crude_bound(gamma, N, S, A, delta=0.05):
    """Agarwal, Jiang, Kakade and Sun's crude bound: with probability 1 - delta, max |Q_hat* - Q*| is at most this."""
    return gamma / (1 - gamma) ** 2 * np.sqrt(2 * np.log(2 * S * A / delta) / N)


def slope(x, y):
    """The slope of log y against log x, by least squares."""
    return np.polyfit(np.log(x), np.log(y), 1)[0]


P, R = random_mdp()
rng = np.random.default_rng(1)
Ns = np.array([10, 30, 100, 300, 1_000, 3_000, 10_000])
errors = [plugin_errors(P, R, 0.9, N, rng=rng) for N in Ns]
mean, q95 = np.array([e.mean() for e in errors]), np.array([np.quantile(e, 0.95) for e in errors])
print(f"slope of the mean error against N, 10 to 10,000: {slope(Ns, mean):.3f}")
for N, q in zip(Ns[::2], q95[::2], strict=True):
    b = crude_bound(0.9, N, 5, 2)
    print(f"N = {N:6,d}: 95th percentile {q:.4f}, bound at delta = 0.05 {b:.3f}, bound / measured {b / q:.0f}")
