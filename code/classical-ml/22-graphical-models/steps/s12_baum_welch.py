import numpy as np
from s06_casino import sample


def e_step(x, start, A, B):
    """Scaled forward-backward for any tables: state posteriors, expected transition counts, log P(x)."""
    T, K = len(x), len(start)
    alpha, beta, c = np.empty((T, K)), np.ones((T, K)), np.empty(T)
    a = start * B[:, x[0]]
    for t in range(T):
        if t:
            a = (alpha[t - 1] @ A) * B[:, x[t]]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (B[:, x[t + 1]] * beta[t + 1]) / c[t + 1]
    gamma = alpha * beta
    # xi summed over t: expected number of i -> j transitions
    xi = (alpha[:-1, :, None] * A[None] * (B[:, x[1:]].T * beta[1:])[:, None, :] / c[1:, None, None]).sum(0)
    return gamma, xi, float(np.log(c).sum())


def m_step(x, gamma, xi):
    """Expected counts, normalised: the start, each row of A, each state's face frequencies."""
    B = np.stack([gamma[x == k].sum(0) for k in range(6)], 1)
    return gamma[0], xi / xi.sum(1, keepdims=True), B / B.sum(1, keepdims=True)


def baum_welch(x, start, A, B, iters=500, tol=1e-6):
    history = []
    for _ in range(iters):
        gamma, xi, ll = e_step(x, start, A, B)
        history.append(ll)
        if len(history) > 1 and history[-1] - history[-2] < tol:
            break
        start, A, B = m_step(x, gamma, xi)
    return (start, A, B), history


if __name__ == "__main__":
    x, z = sample(5000, seed=1)
    guess = (np.array([0.5, 0.5]), np.array([[0.8, 0.2], [0.2, 0.8]]),
             np.array([[1 / 6] * 6, [0.15] * 5 + [0.25]]))  # a guess: one die a little keen on 6
    (start, A, B), history = baum_welch(x, *guess)
    rises = all(b >= a - 1e-9 for a, b in zip(history, history[1:], strict=False))
    print(f"{len(history)} iterations; log-likelihood {history[0]:.2f} -> {history[-1]:.2f}; never fell: {rises}")
    print("A =", np.round(A, 3).tolist())
    print("P(6) per state =", np.round(B[:, 5], 3).tolist())
