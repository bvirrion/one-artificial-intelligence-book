"""Exercise 3: the normal equations square the condition number."""
import common  # noqa: F401
import numpy as np
from s01_rentals import make_rentals
from s03_scores import fit
from s06_more import design


def main():
    table = make_rentals()
    X, y = design(table), table["count"]
    wide = np.column_stack([X, table["feel"]])
    rows = []
    for name, m in (("design", X), ("with feel", wide)):
        normal = np.linalg.solve(m.T @ m, m.T @ y)
        rows.append((name, np.linalg.cond(m), np.linalg.cond(m.T @ m), np.abs(normal - fit(m, y)).max()))
    return rows


if __name__ == "__main__":
    for name, c, cc, gap in main():
        print(f"{name:10s} cond(X) {c:9.1f}  cond(XtX) {cc:12.1f}  cond(X)^2 {c * c:12.1f}  largest gap {gap:.2e}")
