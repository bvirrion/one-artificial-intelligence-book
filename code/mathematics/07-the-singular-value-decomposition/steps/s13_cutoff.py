"""How small is too small? Keep tiny singular values, and noise pays."""
import numpy as np

rng = np.random.default_rng(5)
x = np.linspace(0, 1, 40)
A = np.vander(x, 18, increasing=True)
truth = rng.normal(size=18)
b = A @ truth + 1e-4 * rng.normal(size=40)
S = np.linalg.svd(A, compute_uv=False)
print("cond:", f"{S[0] / S[-1]:.3g}")
print(f"{'rcond':>8}{'kept':>6}{'residual':>12}{'coefficient size':>18}{'fit error off the grid':>24}")
grid = np.linspace(0, 1, 401)
G = np.vander(grid, 18, increasing=True)
for rcond in (1e-16, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
    w = np.linalg.pinv(A, rcond=rcond) @ b
    kept = int((S > rcond * S[0]).sum())
    off = np.abs(G @ w - G @ truth).max()
    print(f"{rcond:>8.0e}{kept:>6}{np.linalg.norm(A @ w - b):>12.3e}{np.linalg.norm(w):>18.3e}{off:>24.3e}")
