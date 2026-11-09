import numpy as np
from scipy.stats import norm


def expected_improvement(mean, sd, best):
    """E[max(Y - best, 0)] for Y normal with this mean and sd, in closed form."""
    g = (mean - best) / sd
    return (mean - best) * norm.cdf(g) + sd * norm.pdf(g)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    best = 0.91
    print(f"best so far {best}; Y normal with this mean and sd; improvement max(Y - best, 0)")
    print("mean    sd       closed form   Monte Carlo, 1e6 draws   2 se")
    for mean, sd in ((0.90, 0.001), (0.90, 0.01), (0.90, 0.05), (0.91, 0.01), (0.92, 0.001), (0.85, 0.05)):
        gain = np.maximum(rng.normal(mean, sd, 1_000_000) - best, 0)
        print(f"{mean:.2f}   {sd:.3f}    {expected_improvement(mean, sd, best):.6f}      {gain.mean():.6f}"
              f"                 {2 * gain.std() / 1000:.6f}")
