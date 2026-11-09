"""Singular vectors have no fixed sign: compare products, never vectors."""
import numpy as np

A = np.array([[2.0, 1.0], [0.0, 1.5], [1.0, 0.5]])
U, S, Vh = np.linalg.svd(A, full_matrices=False)
w, V = np.linalg.eigh(A.T @ A)
V = V[:, ::-1]
print("first right vector from svd: ", Vh[0].round(4))
print("first right vector from eigh:", V[:, 0].round(4))
print("second from svd: ", Vh[1].round(4))
print("second from eigh:", V[:, 1].round(4))
print("pieces agree:", np.allclose(np.outer(Vh[0], Vh[0]), np.outer(V[:, 0], V[:, 0])))
Uf, Vf = U.copy(), Vh.copy()
Uf[:, 0], Vf[0] = -Uf[:, 0], -Vf[0]
print("flip one pair, rebuilt gap:", np.abs((Uf * S) @ Vf - A).max())
