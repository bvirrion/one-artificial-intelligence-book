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


P, R = random_mdp()
rng = np.random.default_rng(1)
for N in (10, 100, 1_000, 10_000):
    err = plugin_errors(P, R, 0.9, N, rng=rng)
    print(f"N = {N:6,d} samples per pair: max-norm error of Q_hat*, mean {err.mean():.4f}, "
          f"95th percentile {np.quantile(err, 0.95):.4f} over 100 seeds")
