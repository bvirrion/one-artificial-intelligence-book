import numpy as np
import torch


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


SHAPES = [(1,), (3,), (2, 3), (2, 1), (1, 3), (3, 1), (4, 1, 3), (2, 3, 1)]


def random_program(rng, tensors):
    nodes = list(tensors)
    for _ in range(int(rng.integers(3, 12))):
        a = nodes[int(rng.integers(len(nodes)))]
        b = nodes[int(rng.integers(len(nodes)))]
        kind = int(rng.integers(5))
        if kind == 0:
            nodes.append(a * b)
        elif kind == 1:
            nodes.append(a + b)
        elif kind == 2:
            nodes.append(a - b)
        elif kind == 3:
            nodes.append(a.exp())
        elif a.data.ndim == 2 and b.data.ndim == 2 and a.shape[1] == b.shape[0]:
            nodes.append(a @ b)
    return nodes[-1].sum()


def run(seed, make):
    rng = np.random.default_rng(seed)
    shapes = [SHAPES[int(rng.integers(len(SHAPES)))] for _ in range(4)]
    arrays = [rng.normal(scale=0.3, size=s) for s in shapes]
    tensors = [make(a) for a in arrays]
    try:
        return tensors, random_program(rng, tensors)
    except (ValueError, RuntimeError):
        return tensors, None


def compare(trials):
    worst, count, skipped, seed = 0.0, 0, 0, 0
    while count < trials:
        mine, out = run(seed, Tensor)
        theirs, theirs_out = run(seed, lambda a: torch.tensor(a, requires_grad=True))
        seed += 1
        if out is None or theirs_out is None or not np.isfinite(out.data):
            skipped += 1
            continue
        count += 1
        backward(out)
        grads = torch.autograd.grad(theirs_out, theirs, allow_unused=True)
        for m, g in zip(mine, grads, strict=True):
            expected = np.zeros(m.shape) if g is None else g.numpy()
            assert m.grad.shape == expected.shape
            worst = max(worst, float(np.abs(m.grad - expected).max()))
    return worst, skipped


worst, skipped = compare(500)
print(f"500 random programs, {skipped} skipped by a shape mismatch or an overflow")
print(f"largest gap to torch.autograd: {worst:.1e}")
