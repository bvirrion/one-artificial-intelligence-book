"""A non-convex problem: minimise (x^2 - 1)^2 + 0.3 x subject to x >= 0.5, and its dual."""
import numpy as np

x = np.linspace(-2.5, 2.5, 50_001)
f = (x ** 2 - 1) ** 2 + 0.3 * x


def dual(mu):
    """The smallest value of the Lagrangian f(x) + mu (0.5 - x) over x, searched on a fine grid."""
    lagrangian = f + mu * (0.5 - x)
    i = np.argmin(lagrangian)
    return lagrangian[i], x[i]


if __name__ == "__main__":
    feasible = x >= 0.5
    primal = f[feasible].min()
    print(f"primal: best {primal:.4f} at x = {x[feasible][np.argmin(f[feasible])]:.4f}")
    mus = np.linspace(0, 1.5, 301)
    values = [dual(mu) for mu in mus]
    best = int(np.argmax([v for v, _ in values]))
    print(f"dual: largest {values[best][0]:.4f} at mu = {mus[best]:.3f}; duality gap {primal - values[best][0]:.4f}")
    for mu in (mus[best] - 0.01, mus[best] + 0.01):
        print(f"  mu = {mu:.3f}: the Lagrangian's minimiser is x = {dual(mu)[1]:+.4f}")
