"""A Hessian-vector product: run the reverse sweep on dual numbers. The engine needs no change."""
import contextlib
import io
import runpy
from pathlib import Path

with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(Path(__file__).resolve().parents[1] / "steps" / "s04_topological.py"), run_name="exercise")
Value, backward = ns["Value"], ns["backward"]


class Dual:
    def __init__(self, value, tangent=0.0):
        self.value, self.tangent = value, tangent

    def __add__(self, other):
        other = other if isinstance(other, Dual) else Dual(other)
        return Dual(self.value + other.value, self.tangent + other.tangent)

    __radd__ = __add__

    def __mul__(self, other):
        other = other if isinstance(other, Dual) else Dual(other)
        return Dual(self.value * other.value, self.tangent * other.value + self.value * other.tangent)

    __rmul__ = __mul__


def f(a, b):
    return a * a * b + b * b * b


def hvp(a0, b0, va, vb):
    a, b = Value(Dual(a0, va)), Value(Dual(b0, vb))
    backward(f(a, b))
    return (a.grad.value, b.grad.value), (a.grad.tangent, b.grad.tangent)


g, h1 = hvp(2.0, 3.0, 1.0, 0.0)
_, h2 = hvp(2.0, 3.0, 0.0, 1.0)
print("gradient at (2, 3):", g)
print("Hessian row 1:", h1)
print("Hessian row 2:", h2)
print("expected gradient", (2 * 2 * 3, 2 * 2 + 3 * 9), " expected Hessian", ((2 * 3, 2 * 2), (2 * 2, 6 * 3)))
