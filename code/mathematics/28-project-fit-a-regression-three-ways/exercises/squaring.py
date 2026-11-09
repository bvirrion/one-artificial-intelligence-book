"""Weekend problem: why squaring costs so much. Every number the problem asks for."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

import numpy as np  # noqa: E402
from s01_fitters import digits, fit_normal  # noqa: E402
from s04_nist import load  # noqa: E402
from scipy.linalg import solve_triangular  # noqa: E402


def fit_qr(x, y):
    q, r = np.linalg.qr(x)
    return solve_triangular(r, q.T @ y)


print("Part I: a 2 x 2 system and its worst right-hand side")
a = np.array([[1.0, 1.0], [1.0, 1.0001]])
u, s, vt = np.linalg.svd(a)
b = u[:, 0] * s[0]                                     # the right-hand side for x = v_1
db = 1e-8 * u[:, 1]                                    # a small change along u_2
x, dx = np.linalg.solve(a, b), np.linalg.solve(a, db)
change_b, change_x = np.linalg.norm(db) / np.linalg.norm(b), np.linalg.norm(dx) / np.linalg.norm(x)
print(f"  condition {s[0] / s[1]:.6e}; relative change in b {change_b:.6e}, in x {change_x:.6e}, "
      f"ratio {change_x / change_b:.6e}")

print("Part II: squaring, exactly and in floats")
for eps in (1e-6, 1e-7, 1e-8):
    x = np.array([[1.0, 1.0], [eps, 0.0], [0.0, eps]])
    gram = x.T @ x
    print(f"  eps {eps:.0e}: cond(X) {np.linalg.cond(x):.3e}, cond(X)^2 {np.linalg.cond(x) ** 2:.3e}, "
          f"computed X^T X has 1 + eps^2 stored as {float(gram[0, 0])!r}, its rank {np.linalg.matrix_rank(gram)}")

print("Part III: the rule against Longley and Filip")
for name in ("Longley", "Filip"):
    certified, y, p = load(name)
    x = np.column_stack([np.ones(len(y)), p]) if name == "Longley" else np.vander(p[:, 0], 11, increasing=True)
    unit = x / np.linalg.norm(x, axis=0)
    for label, k in (("raw columns", np.linalg.cond(x)), ("unit columns", np.linalg.cond(unit))):
        print(f"  {name:>7}, {label:>12}: log10 k {np.log10(k):5.2f}; rule: qr {16 - np.log10(k):6.2f}, "
              f"normal {16 - 2 * np.log10(k):6.2f}")
    print(f"  {name:>7}, measured: qr {digits(fit_qr(x, y), certified):.2f}, "
          f"normal {digits(fit_normal(x, y), certified):.2f}")
