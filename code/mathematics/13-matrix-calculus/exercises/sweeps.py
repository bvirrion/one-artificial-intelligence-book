"""A full Jacobian of a chain by m backward products or by n forward ones: which end is cheaper?"""
import numpy as np


def by_rows(Js, m):
    rows = []
    for i in range(m):
        out = np.eye(m)[i]
        for J in reversed(Js):
            out = out @ J
        rows.append(out)
    return np.vstack(rows)


def by_columns(Js, n):
    columns = []
    for j in range(n):
        out = np.eye(n)[j]
        for J in Js:
            out = J @ out
        columns.append(out)
    return np.column_stack(columns)


def operations(widths):
    """Multiplications for all rows (m products from the left), and all columns (n products from the right)."""
    n, m = widths[0], widths[-1]
    one_sweep = sum(widths[i] * widths[i + 1] for i in range(len(widths) - 1))
    return m * one_sweep, n * one_sweep


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    widths = [3, 8, 8, 2]
    Js = [rng.normal(size=(widths[i + 1], widths[i])) for i in range(3)]
    full = Js[2] @ Js[1] @ Js[0]
    print("rows gap:", np.abs(by_rows(Js, 2) - full).max(), " columns gap:", np.abs(by_columns(Js, 3) - full).max())
    for widths in ([1000, 100, 100, 1], [1, 100, 100, 1000], [100, 100, 100, 100]):
        rows, columns = operations(widths)
        print(widths, f"backward {rows:.3g}  forward {columns:.3g}")
