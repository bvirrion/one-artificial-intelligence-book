"""Singular values through A.T @ A: the shortcut that squares the problem."""
import numpy as np

rng = np.random.default_rng(2)
U, _ = np.linalg.qr(rng.normal(size=(6, 4)))
V, _ = np.linalg.qr(rng.normal(size=(4, 4)))
true = np.array([1.0, 1e-3, 1e-7, 1e-10])
A = U @ np.diag(true) @ V.T

by_svd = np.linalg.svd(A, compute_uv=False)
with np.errstate(invalid="ignore"):
    by_eig = np.sqrt(np.linalg.eigvalsh(A.T @ A))[::-1]
print("true:   ", true)
print("by svd: ", by_svd)
print("by eig: ", by_eig)
print("relative error, svd:", np.abs(by_svd - true) / true)
print("relative error, eig:", np.abs(by_eig - true) / true)
