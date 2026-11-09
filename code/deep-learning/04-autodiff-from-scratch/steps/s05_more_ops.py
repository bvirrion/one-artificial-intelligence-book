import math
import random


def wrap(x):
    return x if isinstance(x, Value) else Value(float(x))


class Value:
    def __init__(self, data, parents=(), vjp=None, op=""):
        self.data = data
        self.parents = parents
        self.vjp = vjp
        self.op = op
        self.grad = 0.0

    def __repr__(self):
        return f"Value({self.data:g}, op={self.op!r}, grad={self.grad:g})"

    def __add__(self, other):
        other = wrap(other)
        return Value(self.data + other.data, (self, other), lambda g: (g, g), "+")

    def __mul__(self, other):
        other = wrap(other)
        a, b = self.data, other.data
        return Value(a * b, (self, other), lambda g: (g * b, g * a), "*")

    def __sub__(self, other):
        other = wrap(other)
        return Value(self.data - other.data, (self, other), lambda g: (g, -g), "-")

    def __truediv__(self, other):
        other = wrap(other)
        a, b = self.data, other.data
        return Value(a / b, (self, other), lambda g: (g / b, -g * a / b**2), "/")

    def exp(self):
        e = math.exp(self.data)
        return Value(e, (self,), lambda g: (g * e,), "exp")

    def log(self):
        a = self.data
        return Value(math.log(a), (self,), lambda g: (g / a,), "log")

    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, (self,), lambda g: (g * (1 - t**2),), "tanh")

    __radd__ = __add__
    __rmul__ = __mul__


def topological_order(out):
    order, seen = [], set()

    def visit(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        for parent in node.parents:
            visit(parent)
        order.append(node)

    visit(out)
    return order


def backward(out):
    out.grad = 1.0
    for node in reversed(topological_order(out)):
        if node.vjp is not None:
            for parent, part in zip(node.parents, node.vjp(node.grad), strict=True):
                parent.grad = parent.grad + part


def f(a, b):
    c = a * b + a / b
    return (c.tanh() + (a * a + 1.0).log()) * (b - 0.5 * a).exp()


def numeric(a, b, h=1e-6):
    fa = (f(Value(a + h), Value(b)).data - f(Value(a - h), Value(b)).data) / (2 * h)
    fb = (f(Value(a), Value(b + h)).data - f(Value(a), Value(b - h)).data) / (2 * h)
    return fa, fb


random.seed(0)
worst = 0.0
for _ in range(100):
    a, b = Value(random.uniform(-2, 2)), Value(random.uniform(0.2, 2))
    backward(f(a, b))
    na, nb = numeric(a.data, b.data)
    worst = max(worst, abs(a.grad - na), abs(b.grad - nb))
print("100 random points, largest gap to a central difference:", f"{worst:.1e}")
