"""Exercise 8: Fibonacci by a matrix, by its eigenvalues, and where the digits run out."""
import numpy as np

A = np.array([[1.0, 1.0], [1.0, 0.0]])
phi = (1 + np.sqrt(5)) / 2
values, V = np.linalg.eigh(A)
print("eigenvalues:", values.round(6), " phi:", round(phi, 6))
fib = [0, 1]
for _ in range(120):
    fib.append(fib[-1] + fib[-2])
first_wrong = {}
for name, f in (
    ("formula", lambda k: round(phi ** k / np.sqrt(5))),
    ("eigh", lambda k: round((V @ np.diag(values ** k) @ V.T)[0, 1])),
):
    for k in range(1, 121):
        if f(k) != fib[k]:
            first_wrong[name] = k
            break
print("first wrong k:", first_wrong)
print("F(70) =", fib[70], " 2**53 =", 2 ** 53)
for k in range(60, 90):
    if fib[k] > 2 ** 53:
        print("first Fibonacci number past 2**53: k =", k)
        break
print("ratio F(31)/F(30):", fib[31] / fib[30])
