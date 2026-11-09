"""KL is never negative: a thousand random pairs of distributions."""
import numpy as np
from scipy.special import rel_entr


def kl(p, q):
    """KL(p || q) in bits: the data come from p, the model is q."""
    return rel_entr(p, q).sum() / np.log(2)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    values = []
    for _ in range(1_000):
        k = int(rng.integers(2, 20))
        p, q = rng.dirichlet(np.ones(k)), rng.dirichlet(np.ones(k))
        values.append(kl(p, q))
    print(f"smallest KL over 1000 pairs: {min(values):.6f} bits   largest: {max(values):.4f}")
    p = rng.dirichlet(np.ones(6))
    print(f"KL(p || p) = {kl(p, p):.1e}")
