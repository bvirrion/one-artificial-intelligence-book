import numpy as np


def unbroadcast(g, shape):
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and g.shape[axis] != 1:
            g = g.sum(axis=axis, keepdims=True)
    return g


class Tensor:
    def __init__(self, data, parents=(), vjp=None, op=""):
        self.data = np.asarray(data, dtype=np.float64)
        self.parents = parents
        self.vjp = vjp
        self.op = op
        self.grad = np.zeros_like(self.data)

    @property
    def shape(self):
        return self.data.shape

    def __add__(self, other):
        s, t = self.shape, other.shape
        return Tensor(self.data + other.data, (self, other), lambda g: (unbroadcast(g, s), unbroadcast(g, t)), "+")

    def __mul__(self, other):
        a, b = self.data, other.data
        s, t = self.shape, other.shape
        return Tensor(a * b, (self, other), lambda g: (unbroadcast(g * b, s), unbroadcast(g * a, t)), "*")

    def __matmul__(self, other):
        a, b = self.data, other.data
        return Tensor(a @ b, (self, other), lambda g: (g @ b.T, a.T @ g), "@")

    def sum(self):
        shape = self.shape
        return Tensor(self.data.sum(), (self,), lambda g: (g * np.ones(shape),), "sum")

    def mean(self):
        shape, n = self.shape, self.data.size
        return Tensor(self.data.mean(), (self,), lambda g: (g * np.ones(shape) / n,), "mean")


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
    out.grad = np.ones_like(out.data)
    for node in reversed(topological_order(out)):
        if node.vjp is not None:
            for parent, part in zip(node.parents, node.vjp(node.grad), strict=True):
                parent.grad = parent.grad + part


def check(fn, *arrays, h=1e-6):
    tensors = [Tensor(a.copy()) for a in arrays]
    backward(fn(*tensors))
    worst = 0.0
    for t, a in zip(tensors, arrays, strict=True):
        for i in np.ndindex(a.shape):
            up, down = [x.copy() for x in arrays], [x.copy() for x in arrays]
            k = next(j for j, v in enumerate(arrays) if v is a)
            up[k][i] += h
            down[k][i] -= h
            num = (fn(*map(Tensor, up)).data - fn(*map(Tensor, down)).data) / (2 * h)
            worst = max(worst, abs(num - t.grad[i]))
    return worst


rng = np.random.default_rng(0)
cases = [((3,), (1,)), ((3,), ()), ((2, 3), (3,)), ((2, 3), (2, 1)), ((3, 1), (1, 4)), ((2, 1, 3), (4, 1))]
for s, t in cases:
    a, b = rng.normal(size=s), rng.normal(size=t)
    gap = max(check(lambda u, v: (u + v * v).sum(), a, b), check(lambda u, v: (u * v).sum(), a, b))
    print(f"{s!s:10} {t!s:7} grads {Tensor(a).shape!s:10} {Tensor(b).shape!s:7} gap {gap:.0e}")
