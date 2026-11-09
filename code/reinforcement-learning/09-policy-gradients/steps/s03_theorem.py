import numpy as np

GAMMA = 0.9
# P[s, a] is the distribution over the next state 0, 1, 2 or the end
P = np.array([[[0.0, 0.8, 0.2, 0.0], [0.0, 0.1, 0.9, 0.0]],
              [[0.5, 0.0, 0.0, 0.5], [0.0, 0.0, 0.3, 0.7]],
              [[0.0, 0.6, 0.0, 0.4], [0.2, 0.0, 0.0, 0.8]]])
R = np.array([[0.0, 1.0], [2.0, -1.0], [0.5, 3.0]])  # r(s, a)


def solve(theta):
    """A softmax policy per state; returns pi, the state-to-state matrix under pi, V and Q."""
    pi = np.exp(theta) / np.exp(theta).sum(axis=1, keepdims=True)
    p_pi = np.einsum("sa,sat->st", pi, P[:, :, :3])
    v = np.linalg.solve(np.eye(3) - GAMMA * p_pi, (pi * R).sum(axis=1))
    return pi, p_pi, v, R + GAMMA * P[:, :, :3] @ v


def finite_differences(theta, h=1e-6):
    grad = np.zeros_like(theta)
    for i in np.ndindex(theta.shape):
        up, down = theta.copy(), theta.copy()
        up[i] += h
        down[i] -= h
        grad[i] = (solve(up)[2][0] - solve(down)[2][0]) / (2 * h)
    return grad


def theorem(theta):
    """Sum over s of d(s) sum over a of grad pi(a|s) Q(s, a): no derivative of d anywhere."""
    pi, p_pi, v, q = solve(theta)
    d = np.linalg.inv(np.eye(3) - GAMMA * p_pi)[0]  # discounted visits to each state, from state 0
    # for a softmax, the sum over a of Q(s, a) d pi(a|s) / d theta(s, b) is pi(b|s) (Q(s, b) - V(s))
    return d[:, None] * pi * (q - v[:, None])


theta = np.random.default_rng(0).normal(size=(3, 2))
fd, th = finite_differences(theta), theorem(theta)
print("J =", round(solve(theta)[2][0], 6))
print("finite differences\n", fd.round(6))
print("policy gradient theorem\n", th.round(6))
print(f"largest difference {np.abs(fd - th).max():.1e}")
assert np.abs(fd - th).max() < 1e-6
