"""Weekend problem: digits lost against the logarithm of the condition number, on Hilbert matrices."""
from fractions import Fraction

import numpy as np
from scipy.linalg import invhilbert


def hilbert(n):
    return np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])


def exact_cond_1(n):
    """The condition number in the largest-column-sum norm, exactly, from the integer inverse."""
    H = [[Fraction(1, i + j + 1) for j in range(n)] for i in range(n)]
    inv = invhilbert(n, exact=True)
    norm_h = max(sum(H[i][j] for i in range(n)) for j in range(n))
    norm_i = max(sum(abs(int(inv[i, j])) for i in range(n)) for j in range(n))
    return float(norm_h * norm_i)


def digits(n):
    A = hilbert(n)
    truth = np.ones(n)
    x = np.linalg.solve(A, A @ truth)
    return -np.log10(np.abs(x - truth).max())


if __name__ == "__main__":
    print(f"{'n':>3}{'cond (svd)':>12}{'cond1 exact':>13}{'log10 cond':>12}{'16 - log':>10}{'digits':>9}")
    for n in range(2, 17):
        S = np.linalg.svd(hilbert(n), compute_uv=False)
        cond = S[0] / S[-1]
        log_cond = np.log10(cond)
        print(f"{n:>3}{cond:>12.3g}{exact_cond_1(n):>13.3g}{log_cond:>12.2f}{16 - log_cond:>10.2f}{digits(n):>9.2f}")
    n = np.arange(2, 13)
    conds = [np.linalg.cond(hilbert(int(k))) for k in n]
    slope = np.polyfit(n, np.log10(conds), 1)[0]
    print("log10 cond grows by", slope.round(3), "per unit of n")
