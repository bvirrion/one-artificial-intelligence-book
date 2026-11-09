"""A small deep-learning framework on NumPy, in float64: what torch.nn and torch.optim do, without the speed.

Book 3, chapter 6 builds it and tests it against PyTorch. Frozen from there on.
"""
import numpy as np

_rng = np.random.default_rng(0)


def manual_seed(seed):
    global _rng
    _rng = np.random.default_rng(seed)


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

    def __neg__(self):
        return self * Tensor(-1.0)

    def __sub__(self, other):
        return self + (-other)

    def __matmul__(self, other):
        a, b = self.data, other.data
        return Tensor(a @ b, (self, other), lambda g: (g @ b.T, a.T @ g), "@")

    def t(self):
        return Tensor(self.data.T, (self,), lambda g: (g.T,), "t")

    def exp(self):
        e = np.exp(self.data)
        return Tensor(e, (self,), lambda g: (g * e,), "exp")

    def log(self):
        a = self.data
        return Tensor(np.log(a), (self,), lambda g: (g / a,), "log")

    def relu(self):
        mask = self.data > 0
        return Tensor(self.data * mask, (self,), lambda g: (g * mask,), "relu")

    def sum(self):
        shape = self.shape
        return Tensor(self.data.sum(), (self,), lambda g: (g * np.ones(shape),), "sum")

    def mean(self):
        shape, n = self.shape, self.data.size
        return Tensor(self.data.mean(), (self,), lambda g: (g * np.ones(shape) / n,), "mean")

    def sum_rows(self):
        shape = self.shape
        return Tensor(self.data.sum(1, keepdims=True), (self,), lambda g: (np.broadcast_to(g, shape),), "sum_rows")

    def pick(self, rows, cols):
        shape = self.shape

        def vjp(g):
            out = np.zeros(shape)
            np.add.at(out, (rows, cols), g)
            return (out,)

        return Tensor(self.data[rows, cols], (self,), vjp, "pick")

    def backward(self):
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            node, finished = stack.pop()
            if finished:
                order.append(node)
            elif id(node) not in seen:
                seen.add(id(node))
                stack.append((node, True))
                stack.extend((parent, False) for parent in node.parents)
        self.grad = np.ones_like(self.data)
        for node in reversed(order):
            if node.vjp is not None:
                for parent, part in zip(node.parents, node.vjp(node.grad), strict=True):
                    parent.grad = parent.grad + part


class Parameter(Tensor):
    pass


class Module:
    def __init__(self):
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_children", {})

    def __setattr__(self, name, value):
        if isinstance(value, Parameter):
            self._parameters[name] = value
        elif isinstance(value, Module):
            self._children[name] = value
        object.__setattr__(self, name, value)

    def __call__(self, *args):
        return self.forward(*args)

    def _walk(self, prefix=""):
        for name, p in self._parameters.items():
            yield prefix + name, p
        for name, child in self._children.items():
            yield from child._walk(prefix + name + ".")

    def named_parameters(self):
        seen = set()
        for name, p in self._walk():
            if id(p) not in seen:
                seen.add(id(p))
                yield name, p

    def parameters(self):
        return [p for _, p in self.named_parameters()]

    def num_parameters(self):
        return sum(p.data.size for p in self.parameters())

    def zero_grad(self):
        for p in self.parameters():
            p.grad = np.zeros_like(p.data)

    def state_dict(self):
        return {name: p.data.copy() for name, p in self._walk()}

    def load_state_dict(self, state):
        mine = dict(self._walk())
        if set(mine) != set(state):
            raise KeyError(f"keys differ: {sorted(set(mine) ^ set(state))}")
        for name, p in mine.items():
            value = np.asarray(state[name], dtype=np.float64)
            if value.shape != p.shape:
                raise ValueError(f"{name}: expected shape {p.shape}, got {value.shape}")
            p.data = value.copy()


class Linear(Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        k = 1.0 / np.sqrt(in_features)
        self.weight = Parameter(_rng.uniform(-k, k, (out_features, in_features)))
        self.bias = Parameter(_rng.uniform(-k, k, (out_features,)))

    def forward(self, x):
        return x @ self.weight.t() + self.bias


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class Sequential(Module):
    def __init__(self, *modules):
        super().__init__()
        for i, m in enumerate(modules):
            setattr(self, str(i), m)

    def __getitem__(self, i):
        return self._children[str(i)]

    def forward(self, x):
        for m in self._children.values():
            x = m(x)
        return x


def log_softmax(logits):
    shifted = logits - Tensor(logits.data.max(axis=1, keepdims=True))
    return shifted - shifted.exp().sum_rows().log()


def cross_entropy(logits, targets):
    targets = np.asarray(targets)
    return -log_softmax(logits).pick(np.arange(len(targets)), targets).mean()


class SGD:
    def __init__(self, parameters, lr):
        self.parameters, self.lr = list(parameters), lr

    def zero_grad(self):
        for p in self.parameters:
            p.grad = np.zeros_like(p.data)

    def step(self):
        for p in self.parameters:
            p.data -= self.lr * p.grad
