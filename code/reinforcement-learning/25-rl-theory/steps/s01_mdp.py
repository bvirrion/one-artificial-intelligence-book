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


P, R = random_mdp()
Q = value_iteration(P, R, 0.9)
print(f"5 states, 2 actions, gamma 0.9: V* = {np.round(Q.max(1), 3)}, greedy actions {Q.argmax(1)}")
print(f"largest one-step reward {R.max():.3f}; V* is at most 1 / (1 - gamma) = {1 / (1 - 0.9):.1f}")
