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

    def __neg__(self):
        return self * Tensor(-1.0)

    def __sub__(self, other):
        return self + (-other)

    def exp(self):
        e = np.exp(self.data)
        return Tensor(e, (self,), lambda g: (g * e,), "exp")

    def log(self):
        a = self.data
        return Tensor(np.log(a), (self,), lambda g: (g / a,), "log")

    def sum_axis(self, axis):
        shape = self.shape
        return Tensor(self.data.sum(axis, keepdims=True), (self,), lambda g: (np.broadcast_to(g, shape),), "sum_axis")

    def __truediv__(self, other):
        a, b = self.data, other.data
        s, t = self.shape, other.shape
        return Tensor(a / b, (self, other), lambda g: (unbroadcast(g / b, s), unbroadcast(-g * a / b**2, t)), "/")

    def reshape(self, *new):
        shape = self.shape
        return Tensor(self.data.reshape(*new), (self,), lambda g: (g.reshape(shape),), "reshape")

    def transpose(self, *axes):
        inverse = np.argsort(axes)
        return Tensor(self.data.transpose(*axes), (self,), lambda g: (g.transpose(*inverse),), "transpose")

    def __getitem__(self, index):
        shape = self.shape

        def vjp(g):
            out = np.zeros(shape)
            np.add.at(out, index, g)
            return (out,)

        return Tensor(self.data[index], (self,), vjp, "index")

    def pick(self, rows, cols):
        shape = self.shape

        def vjp(g):
            out = np.zeros(shape)
            np.add.at(out, (rows, cols), g)
            return (out,)

        return Tensor(self.data[rows, cols], (self,), vjp, "pick")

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
A = rng.normal(size=(2, 3, 4))
weights = rng.normal(size=(6, 4))
perm = rng.normal(size=(4, 3, 2))
programs = {
    "reshape": lambda a: (a.reshape(6, 4) * Tensor(weights)).sum(),
    "transpose": lambda a: (a.transpose(2, 1, 0) * Tensor(perm)).sum(),
    "slice": lambda a: (a[0, 1:] * a[1, :2]).sum(),
    "repeated index": lambda a: a[np.array([0, 0, 1])].sum(),
}
for name, fn in programs.items():
    print(f"{name:15s} gap {check(fn, A):.1e}")
