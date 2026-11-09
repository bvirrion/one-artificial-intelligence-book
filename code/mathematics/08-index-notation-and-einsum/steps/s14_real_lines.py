"""Four lines as they appear in real code, each with the loop that checks it."""
import numpy as np

rng = np.random.default_rng(5)
X = rng.normal(size=(6, 4))
Y = rng.normal(size=(5, 4))
M = rng.normal(size=(4, 4))

gram = np.einsum("ni,mi->nm", X, Y)
loop = np.array([[sum(X[n, i] * Y[m, i] for i in range(4)) for m in range(5)] for n in range(6)])
print("Gram matrix:", gram.shape, " gap:", np.abs(gram - loop).max())

U = X / np.linalg.norm(X, axis=1, keepdims=True)
V = Y / np.linalg.norm(Y, axis=1, keepdims=True)
cos = np.einsum("ni,mi->nm", U, V)
loop = np.array([[X[n] @ Y[m] / np.linalg.norm(X[n]) / np.linalg.norm(Y[m]) for m in range(5)] for n in range(6)])
print("pairwise cosine:", cos.shape, " gap:", np.abs(cos - loop).max(), " largest:", np.abs(cos).max().round(3))

Z = X - X.mean(axis=0)
total = np.einsum("ni,ni->", Z, Z) / 6
print("trace of the covariance:", total.round(6), " by loop:", np.trace(Z.T @ Z / 6).round(6))

u, v = X[0], X[1]
value = np.einsum("i,ij,j->", u, M, v)
loop = sum(u[i] * M[i, j] * v[j] for i in range(4) for j in range(4))
print("bilinear form:", value.round(6), " by loop:", loop.round(6))
