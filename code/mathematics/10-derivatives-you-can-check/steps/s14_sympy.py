"""A second opinion from a symbolic engine, and how long its answer gets."""
import sympy as sp

x = sp.symbols("x")
expr = sp.sin(x ** 2) * sp.exp(-x) / (1 + x ** 2)
deriv = sp.diff(expr, x)
print("derivative:", deriv)

f = sp.lambdify(x, expr, "math")
df = sp.lambdify(x, deriv, "math")
h = 1e-5
print("central:", (f(1.3 + h) - f(1.3 - h)) / (2 * h))
print("sympy:  ", df(1.3))

nested = x
for depth in range(1, 7):
    nested = sp.sin(nested) * (nested + 1)
    print(f"depth {depth}: expression {len(str(nested)):6d} characters, derivative {len(str(sp.diff(nested, x))):8d}")
