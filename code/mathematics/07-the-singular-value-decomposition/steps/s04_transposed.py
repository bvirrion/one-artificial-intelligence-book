"""Rotate, scale, rotate, applied one stage at a time."""
import numpy as np

A = np.array([[2.0, 1.0],
              [0.0, 1.5]])
U, S, Vh = np.linalg.svd(A)
p = np.array([1.0, 1.0])
step1 = Vh @ p
step2 = S * step1
step3 = U @ step2
print("start:   ", p, " length", np.linalg.norm(p).round(4))
print("after Vh:", step1.round(4), " length", np.linalg.norm(step1).round(4))
print("after S: ", step2.round(4), " length", np.linalg.norm(step2).round(4))
print("after U: ", step3.round(4), " length", np.linalg.norm(step3).round(4))
print("A @ p:   ", (A @ p).round(4))
print("U S Vh rebuilds A, largest gap:", np.abs(U @ np.diag(S) @ Vh - A).max())
print("Vh Vh.T - I, largest:", np.abs(Vh @ Vh.T - np.eye(2)).max())

wrong = U @ np.diag(S) @ Vh.T
print("U S Vh.T =")
print(wrong.round(4))
print("largest gap to A:", np.abs(wrong - A).max().round(4))
print("same singular values:", np.linalg.svd(wrong)[1].round(4))
