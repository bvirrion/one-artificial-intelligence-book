import numpy as np

THETA = 0.3  # the target rule: label 1 exactly when x >= 0.3, x uniform on [0, 1]


def sample(m, rng):
    x = rng.random(m)
    return x, (x >= THETA).astype(int)


def learn(x, y):
    """A consistent learner: the threshold at the smallest positive example (1 if there is none)."""
    return x[y == 1].min() if y.any() else 1.0


def error(theta_hat):
    """True error under the uniform distribution: the mass between the learnt and the target threshold."""
    return theta_hat - THETA


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for m in (10, 100, 1000):
        x, y = sample(m, rng)
        print(f"m = {m:4d}: learnt threshold {learn(x, y):.4f}, true error {error(learn(x, y)):.4f}")
