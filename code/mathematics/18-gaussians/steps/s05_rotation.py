"""Independent standard normals depend only on the length, so a rotation changes nothing."""
import numpy as np


def phi(x):
    return np.exp(-0.5 * x ** 2) / np.sqrt(2 * np.pi)


for point in ([1.0, 2.0], [2.0, 1.0], [np.sqrt(5.0), 0.0]):
    x, y = point
    print(f"at ({x:.3f}, {y:.3f}): product of densities {phi(x) * phi(y):.6f}")

rng = np.random.default_rng(4)
z = rng.normal(size=(1_000_000, 5))
Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
print("Q^T Q is the identity:", np.allclose(Q.T @ Q, np.eye(5)))
rotated = z @ Q.T
print("largest gap between the rotated covariance and the identity:")
print(round(float(np.abs(np.cov(rotated.T) - np.eye(5)).max()), 4))
print(f"first coordinate over 1: before {(z[:, 0] > 1).mean():.4f}  after {(rotated[:, 0] > 1).mean():.4f}")
