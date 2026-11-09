import numpy as np

MEANS = np.array([1.0, 2.0, 0.0])  # arm 1 is best
DELTA = 0.01  # every step moves the policy by this KL, whatever its direction


def policy(theta, scale):
    """Three arms; the logits are (theta_0, scale * theta_1, 0). The scale is a choice of coordinates only."""
    z = np.array([theta[0], scale * theta[1], 0.0])
    p = np.exp(z - z.max())
    return p / p.sum()


def gradient_and_fisher(theta, scale):
    p = policy(theta, scale)
    w = np.array([[1.0, 0.0], [0.0, scale], [0.0, 0.0]])  # d logits / d theta
    jac = (np.diag(p) - np.outer(p, p)) @ w  # d p / d theta
    fisher = w.T @ (np.diag(p) - np.outer(p, p)) @ w  # E[score score^T] for a softmax
    return MEANS @ jac, fisher


def climb(scale, natural, target=0.9, limit=5000):
    theta, path = np.array([2.0, 0.0]), []
    while policy(theta, scale)[1] < target and len(path) < limit:
        path.append(policy(theta, scale))
        g, f = gradient_and_fisher(theta, scale)
        d = np.linalg.solve(f, g) if natural else g
        theta = theta + np.sqrt(2 * DELTA / (d @ f @ d)) * d  # KL of the step is about DELTA either way
    return len(path), np.array(path)


print(f"steps of KL {DELTA} until the best arm has probability 0.9; start: theta = (2, 0)")
print("scale of theta_1   plain gradient   natural gradient")
for scale in (1.0, 0.1, 0.01):
    print(f"{scale:16.2f}  {climb(scale, False)[0]:15d}  {climb(scale, True)[0]:17d}")
