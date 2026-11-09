"""Chart data: directions over iterations, error against iteration for two matrices, and quadratic forms."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

A = np.array([[2.0, 1.0], [1.0, 3.0]])
B = np.array([[4.0, 1.0], [1.0, 3.5]])
top = np.linalg.eigh(A)[1][:, 1]
top_angle = np.degrees(np.arctan2(top[1], top[0]))
starts = [np.radians(15 + 30 * i) for i in range(6)]
vs = [np.array([np.cos(t), np.sin(t)]) for t in starts]
with open(OUT / "angles.csv", "w", encoding="utf8") as f:
    f.write("step," + ",".join(f"s{i}" for i in range(6)) + "\n")
    for k in range(0, 9):
        row = []
        for i, v in enumerate(vs):
            a = (np.degrees(np.arctan2(v[1], v[0])) - top_angle + 90) % 180 - 90
            row.append(f"{a:.3f}")
            n = A @ v
            vs[i] = n / np.linalg.norm(n)
        f.write(f"{k}," + ",".join(row) + "\n")


def errs(M, n):
    top = np.linalg.eigh(M)[1][:, -1]
    v = np.array([1.0, 0.3])
    out = []
    for _ in range(n):
        v = M @ v
        v = v / np.linalg.norm(v)
        out.append(abs(v[0] * top[1] - v[1] * top[0]))
    return out


lam_a = np.linalg.eigvalsh(A)
lam_b = np.linalg.eigvalsh(B)
ea, eb = errs(A, 24), errs(B, 24)
with open(OUT / "errors.csv", "w", encoding="utf8") as f:
    f.write("step,A,B,predA,predB\n")
    for k in range(24):
        pa = ea[0] * (lam_a[0] / lam_a[1]) ** k
        pb = eb[0] * (lam_b[0] / lam_b[1]) ** k
        a = f"{ea[k]:.6e}" if ea[k] > 1e-14 else "nan"
        f.write(f"{k + 1},{a},{eb[k]:.6e},{pa:.6e},{pb:.6e}\n")

def write_contours(name, A, levels):
    """Write the curves x.T A x = c as x, y rows, from the form in eigenvector coordinates."""
    values, V = np.linalg.eigh(A)
    t = np.linspace(0, 2 * np.pi, 121)
    s = np.linspace(-3, 3, 121)
    with open(OUT / f"form_{name}.csv", "w", encoding="utf8") as f:
        f.write("x,y\n")
        for c in levels:
            pieces = []
            if values[0] > 0:
                pieces.append(np.column_stack([np.sqrt(c / values[0]) * np.cos(t), np.sqrt(c / values[1]) * np.sin(t)]))
            elif abs(values[0]) < 1e-12:
                for sign in (-1, 1):
                    pieces.append(np.column_stack([s, np.full_like(s, sign * np.sqrt(c / values[1]))]))
            elif c > 0:
                for sign in (-1, 1):
                    pieces.append(np.column_stack([np.sqrt(c) * np.sinh(s), sign * np.sqrt(c / 3) * np.cosh(s)]))
            else:
                for sign in (-1, 1):
                    pieces.append(np.column_stack([sign * np.sqrt(-c) * np.cosh(s), np.sqrt(-c / 3) * np.sinh(s)]))
            for piece in pieces:
                for y in piece:
                    p = V @ y
                    f.write(f"{p[0]:.4f},{p[1]:.4f}\n")
                f.write("nan,nan\n")


write_contours("definite", A, (0.5, 1, 2, 4, 8))
write_contours("semidefinite", np.array([[1.0, 2.0], [2.0, 4.0]]), (0.5, 1, 2, 4, 8))
write_contours("indefinite", np.array([[1.0, 2.0], [2.0, 1.0]]), (-4, -2, -1, 1, 2, 4, 8))
