import numpy as np


class Dual:
    def __init__(self, value, tangent=0.0):
        self.value, self.tangent = value, tangent

    def __add__(self, other):
        return Dual(self.value + other.value, self.tangent + other.tangent)

    def __mul__(self, other):
        return Dual(self.value * other.value, self.tangent * other.value + self.value * other.tangent)

    def tanh(self):
        t = np.tanh(self.value)
        return Dual(t, (1 - t**2) * self.tangent)


def f(a, b):
    return (a * b + a).tanh() * b


print("df/da at (0.5, 2):", f(Dual(0.5, 1.0), Dual(2.0)).tangent)
print("df/db at (0.5, 2):", f(Dual(0.5), Dual(2.0, 1.0)).tangent)
for n, m in ((1, 1000), (1000, 1), (1_000_000, 1), (50, 50)):
    print(f"n={n:8d} m={m:5d}  forward sweeps {n:8d}  reverse sweeps {m:5d}")
