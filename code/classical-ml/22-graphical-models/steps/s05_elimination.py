import itertools

import numpy as np

rng = np.random.default_rng(0)
P0 = np.array([0.6, 0.4])  # the first node's table
T = rng.dirichlet([1, 1], size=(30, 2))  # T[i][a, b] = P(X_{i+1} = b | X_i = a): a chain of binary nodes


def by_enumeration(n):
    """P(X_n = 1): sum the joint over all 2^n assignments. Count the multiplications."""
    total, mults = 0.0, 0
    for x in itertools.product((0, 1), repeat=n):
        p = P0[x[0]]
        for i in range(n - 1):
            p *= T[i][x[i], x[i + 1]]
            mults += 1
        if x[-1] == 1:
            total += p
    return total, mults


def by_elimination(n):
    """Sum out X_1, then X_2, ...: each step is a 2-vector times a 2 by 2 table."""
    message, mults = P0, 0
    for i in range(n - 1):
        message = message @ T[i]
        mults += 4
    return message[1], mults


if __name__ == "__main__":
    print(" n   P(X_n = 1) enumeration   elimination   multiplications: enumeration   elimination")
    for n in (2, 4, 8, 12, 16):
        (a, ma), (b, mb) = by_enumeration(n), by_elimination(n)
        print(f"{n:2d}   {a:22.12f}   {b:11.12f}   {ma:30d}   {mb:11d}")
    print(f"30   {'(not run)':>22s}   {by_elimination(30)[0]:11.12f}   {29 * 2**30:30d}   {by_elimination(30)[1]:11d}")
