import numpy as np
from s05_noise import draw, rbf


def matern32(a, b, length=1.0):
    """Matern with nu = 3/2: (1 + sqrt(3) r / length) exp(-sqrt(3) r / length), r = |a - b|."""
    r = np.sqrt(3) * np.abs(np.subtract.outer(a, b)) / length
    return (1 + r) * np.exp(-r)


def periodic(a, b, period=2.5, length=1.0):
    """exp(-2 sin^2(pi r / period) / length^2): equal values one period apart."""
    return np.exp(-2 * np.sin(np.pi * np.subtract.outer(a, b) / period) ** 2 / length**2)


KERNELS = {
    "RBF": lambda a, b: rbf(a, b),
    "Matern 3/2": lambda a, b: matern32(a, b),
    "periodic": lambda a, b: periodic(a, b),
    "RBF(10) + periodic": lambda a, b: rbf(a, b, 10.0) + periodic(a, b),
    "periodic x RBF(5)": lambda a, b: periodic(a, b) * rbf(a, b, 5.0),
}

if __name__ == "__main__":
    x = np.linspace(0, 10, 201)  # step 0.05: 50 steps make one period of 2.5
    for name, kernel in KERNELS.items():
        f = draw(kernel(x, x) + 1e-8 * np.eye(len(x)), 200)
        crossings = np.mean(np.sum(np.diff(np.sign(f - f.mean(0)), axis=0) != 0, axis=0))
        again = np.corrcoef(f[:-50].ravel(), f[50:].ravel())[0, 1]
        print(f"{name:19s}: crossings of its own mean per draw {crossings:5.1f};"
              f" correlation of f(x) with f(x + 2.5) {again:.3f}")
