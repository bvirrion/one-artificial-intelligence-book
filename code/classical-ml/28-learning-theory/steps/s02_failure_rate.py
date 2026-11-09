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
    eps, runs = 0.1, 10000
    print(f"failure: true error above {eps}, over {runs} runs")
    print("   m   failure rate   (1 - eps)^m   exp(-eps m)")
    for m in (5, 10, 20, 30, 50, 100):
        fails = np.mean([error(learn(*sample(m, rng))) > eps for _ in range(runs)])
        print(f"{m:4d}      {fails:.4f}        {(1 - eps) ** m:.4f}       {np.exp(-eps * m):.4f}")
