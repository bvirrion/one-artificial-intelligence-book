import numpy as np

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    p, runs = 0.3, 1000000
    print(f"mean of m coin flips with P(1) = {p}; how often it misses {p} by more than eps, over {runs} runs")
    print("   m    eps   measured   Hoeffding 2 exp(-2 m eps^2)")
    for m in (50, 200, 1000):
        means = rng.binomial(m, p, runs) / m
        for eps in (0.1, 0.05):
            print(f"{m:4d}   {eps:.2f}   {np.mean(np.abs(means - p) > eps):.5f}    {2 * np.exp(-2 * m * eps**2):.5f}")
