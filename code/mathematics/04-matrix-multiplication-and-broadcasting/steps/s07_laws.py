"""What survives of ordinary algebra: transpose and inverse of a product."""
import numpy as np

rng = np.random.default_rng(1)
A, B, C = rng.normal(size=(3, 3, 3))
print("(AB)C against A(BC):      ", np.abs((A @ B) @ C - A @ (B @ C)).max())
print("(AB).T against B.T A.T:   ", np.abs((A @ B).T - B.T @ A.T).max())
print("(AB).T against A.T B.T:   ", np.abs((A @ B).T - A.T @ B.T).max().round(4))
inv = np.linalg.inv
print("inv(AB) against inv(B)inv(A):", np.abs(inv(A @ B) - inv(B) @ inv(A)).max())
print("inv(AB) against inv(A)inv(B):", np.abs(inv(A @ B) - inv(A) @ inv(B)).max().round(4))
print("det(AB) against det(A)det(B):", abs(np.linalg.det(A @ B) - np.linalg.det(A) * np.linalg.det(B)))
