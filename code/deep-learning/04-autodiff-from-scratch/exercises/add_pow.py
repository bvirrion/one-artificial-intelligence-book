"""A power with a constant exponent, and a square root, added to the scalar engine. What happens at zero?"""
import contextlib
import io
import math
import runpy
from pathlib import Path

STEP = Path(__file__).resolve().parents[1] / "steps" / "s05_more_ops.py"
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(STEP), run_name="exercise")
Value, backward = ns["Value"], ns["backward"]


def power(v, k):
    a = v.data
    return Value(a**k, (v,), lambda g: (g * k * a ** (k - 1),), f"**{k}")


def sqrt(v):
    a = v.data
    r = math.sqrt(a)
    return Value(r, (v,), lambda g: (g * 0.5 / r if r > 0 else g * math.inf,), "sqrt")


x = Value(2.0)
backward(power(x, 3))
print("d/dx x^3 at 2:", x.grad)
x = Value(4.0)
backward(sqrt(x))
print("d/dx sqrt(x) at 4:", x.grad)
x = Value(0.0)
backward(sqrt(x))
print("d/dx sqrt(x) at 0:", x.grad)
x = Value(0.0)
backward(sqrt(x) * Value(0.0))
print("d/dx 0 * sqrt(x) at 0:", x.grad)
x = Value(0.0)
y = sqrt(power(x, 2) + 0.0)
backward(y)
print("d/dx sqrt(x^2) at 0, whose true one-sided slopes are +1 and -1:", x.grad)
