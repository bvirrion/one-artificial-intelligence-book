import math
import time

import numpy as np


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
    order, seen, stack = [], set(), [(out, False)]
    while stack:
        node, finished = stack.pop()
        if finished:
            order.append(node)
        elif id(node) not in seen:
            seen.add(id(node))
            stack.append((node, True))
            stack.extend((parent, False) for parent in node.parents)
    return order


def backward(out):
    out.grad = 1.0
    for node in reversed(topological_order(out)):
        if node.vjp is not None:
            for parent, part in zip(node.parents, node.vjp(node.grad), strict=True):
                parent.grad = parent.grad + part


def matmul_scalars(A, B):
    n = len(A)
    return [[sum((A[i][k] * B[k][j] for k in range(n)), Value(0.0)) for j in range(n)] for i in range(n)]


for n in (8, 16, 32, 64):
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(n, n)), rng.normal(size=(n, n))
    A = [[Value(float(v)) for v in row] for row in a]
    B = [[Value(float(v)) for v in row] for row in b]
    start = time.perf_counter()
    C = matmul_scalars(A, B)
    total = sum((v for row in C for v in row), Value(0.0))
    backward(total)
    scalar = time.perf_counter() - start
    nodes = len(topological_order(total))
    start = time.perf_counter()
    for _ in range(100):
        d = np.ones((n, n)) @ b.T + 0 * (a @ b)
    array = (time.perf_counter() - start) / 100
    gap = np.abs(np.array([[v.grad for v in row] for row in A]) - d).max()
    print(f"n={n:2d}  nodes {nodes:7d}  scalar {scalar * 1e3:8.1f} ms  array {array * 1e6:6.0f} us  gap {gap:.0e}")
