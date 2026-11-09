"""Why the shell has width 1/sqrt(2): the mean and variance of the squared norm."""
import numpy as np

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    z = rng.normal(size=4_000_000)
    print(f"E[z^4] = {(z ** 4).mean():.3f}  (3)")
    print("     d   E[|x|^2]  Var(|x|^2)  std of |x|  1/sqrt(2) = 0.707")
    for d in (2, 10, 100, 1000):
        x = rng.normal(size=(100_000 if d < 1000 else 10_000, d))
        squared = (x ** 2).sum(axis=1)
        print(f"{d:>6}  {squared.mean():>9.1f}  {squared.var():>10.1f}  {np.sqrt(squared).std():>10.3f}")
