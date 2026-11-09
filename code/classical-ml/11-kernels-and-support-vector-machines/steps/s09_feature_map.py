import numpy as np


def phi(x):
    """Every degree-two product of the columns of x, scaled so that phi(x).phi(z) = (x.z)^2."""
    a, b = x[..., 0], x[..., 1]
    return np.stack([a * a, b * b, np.sqrt(2) * a * b], axis=-1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x, z = rng.normal(size=(1000, 2)), rng.normal(size=(1000, 2))
    through_space = np.sum(phi(x) * phi(z), axis=1)
    without_it = np.sum(x * z, axis=1) ** 2
    print(f"largest gap over 1000 pairs {np.max(np.abs(through_space - without_it)):.2e}")
    print("columns in phi for d = 2:", phi(x).shape[1], "  the kernel's cost: one dot product")
