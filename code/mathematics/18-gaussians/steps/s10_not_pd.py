"""A matrix that looks like a covariance and is not one."""
import numpy as np

singular = np.array([[1.0, 1.0], [1.0, 1.0]])
print("eigenvalues of the singular one:", np.linalg.eigvalsh(singular).round(6))
print("with a jitter of 1e-9, its Cholesky factor:")
print(np.linalg.cholesky(singular + 1e-9 * np.eye(2)).round(5))
S = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]])
print("every correlation is at most 0.9. eigenvalues:", np.linalg.eigvalsh(S).round(4))
smallest = np.linalg.eigvalsh(S).min()
print("the jitter this one would need is over", round(float(-smallest), 3))
np.linalg.cholesky(S)
