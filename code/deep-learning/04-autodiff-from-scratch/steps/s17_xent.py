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


def xent_from_ops(logits, y):
    e = logits.exp()
    p = e / e.sum_axis(1)
    return -p.pick(np.arange(len(y)), y).log().mean()


def xent_stable(logits, y):
    z = logits.data
    shifted = z - z.max(axis=1, keepdims=True)
    log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    rows = np.arange(len(y))
    p = np.exp(log_p)

    def vjp(g):
        grad = p.copy()
        grad[rows, y] -= 1.0
        return (g * grad / len(y),)

    return Tensor(-log_p[rows, y].mean(), (logits,), vjp, "xent")


y = np.array([0, 1])
base = np.array([[2.0, 0.5, -1.0], [0.1, 0.2, 0.3]])
for scale in (1, 100, 400, 800):
    z1, z2 = Tensor(base * scale), Tensor(base * scale)
    a, b = xent_from_ops(z1, y), xent_stable(z2, y)
    backward(a)
    backward(b)
    print(f"logits x {scale:3d}  ops {float(a.data):9.4f} any nan in grad {bool(np.isnan(z1.grad).any())!s:5}", end=" ")
    print(f"stable {float(b.data):9.4f} any nan in grad {bool(np.isnan(z2.grad).any())}")
