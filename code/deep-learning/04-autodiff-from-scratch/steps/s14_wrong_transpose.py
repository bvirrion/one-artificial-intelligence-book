import numpy as np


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
        return Tensor(self.data + other.data, (self, other), lambda g: (g, g), "+")

    def __mul__(self, other):
        a, b = self.data, other.data
        return Tensor(a * b, (self, other), lambda g: (g * b, g * a), "*")

    def __matmul__(self, other):
        a, b = self.data, other.data
        return Tensor(a @ b, (self, other), lambda g: (g @ b, a.T @ g), "@")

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
A = rng.normal(size=(3, 3))
sym = rng.normal(size=(3, 3))
sym = sym + sym.T
gen = rng.normal(size=(3, 3))
for name, B in (("square, symmetric B", sym), ("square, general B  ", gen)):
    a, b = Tensor(A.copy()), Tensor(B.copy())
    backward((a @ b).sum())
    print(f"{name} shape {a.grad.shape} correct: {np.allclose(a.grad, np.ones((3, 3)) @ B.T)}")
a, b = Tensor(rng.normal(size=(2, 3))), Tensor(rng.normal(size=(3, 4)))
backward((a @ b).sum())
