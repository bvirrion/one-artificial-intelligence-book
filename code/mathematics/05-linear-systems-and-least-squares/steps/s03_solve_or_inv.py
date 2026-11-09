"""Solve against inv on a hard matrix: which is closer, in which sense?"""
import numpy as np

n = 12
A = np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])
truth = np.ones(n)
b = A @ truth

by_solve = np.linalg.solve(A, b)
by_inv = np.linalg.inv(A) @ b
print(f"{'':<10}{'largest |A x - b|':>20}{'largest |x - truth|':>22}")
print(f"{'solve':<10}{np.abs(A @ by_solve - b).max():>20.2e}{np.abs(by_solve - truth).max():>22.2e}")
print(f"{'inv':<10}{np.abs(A @ by_inv - b).max():>20.2e}{np.abs(by_inv - truth).max():>22.2e}")
