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


x = Tensor(np.array([1.0, 2.0, 3.0]))
bias = Tensor(np.array([0.5]))
for step in range(3):
    y = x + bias
    loss = y.mean()
    bias.grad = np.zeros_like(bias.data)
    backward(loss)
    print(f"step {step}: bias shape {bias.shape}, grad shape {bias.grad.shape}")
    bias.data = bias.data - 0.1 * bias.grad

print("again, with a batch of 1:")
x = Tensor(np.array([1.0]))
bias = Tensor(np.array([0.5]))
backward((x + bias).mean())
print("grad shape", bias.grad.shape, " grad", bias.grad)

print("the same parameter used with two batch sizes:")
p = Tensor(np.array([0.5]))
u, v = Tensor(np.ones(2)), Tensor(np.ones(5))
backward((p + u).sum() + (p + v).sum())
