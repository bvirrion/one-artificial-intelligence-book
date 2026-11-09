"""If A and B are independent, so are A and not-B."""
import numpy as np


def run(seed=0, n=2_000_000):
    rng = np.random.default_rng(seed)
    a = rng.random(n) < 0.3
    b = rng.random(n) < 0.6
    return (a & ~b).mean(), a.mean() * (~b).mean()


if __name__ == "__main__":
    both, product = run()
    print(f"P(A and not B) {both:.4f}  P(A) P(not B) {product:.4f}  exact {0.3 * 0.4:.4f}")
