"""The tiny compiler's graph language: each node has an operator, its inputs and a shape,
inferred when the node is built. Binary operators broadcast as NumPy does; tensors have
rank 0, 1 or 2; every value is a float64."""


class ShapeError(ValueError):
    pass


def broadcast(a, b):
    """NumPy's rule: align the shapes on the right; each pair equal, or one of them 1."""
    pa, pb = (1,) * (len(b) - len(a)) + a, (1,) * (len(a) - len(b)) + b
    if any(x != y and 1 not in (x, y) for x, y in zip(pa, pb, strict=True)):
        raise ShapeError(f"cannot broadcast {a} with {b}")
    return tuple(max(x, y) for x, y in zip(pa, pb, strict=True))


class Node:
    def __init__(self, graph, op, inputs, shape, name, value=None):
        self.graph, self.op, self.inputs, self.shape = graph, op, inputs, shape
        self.name, self.value = name, value

    def __add__(self, other):
        return self.graph.add(self, other)

    def __mul__(self, other):
        return self.graph.mul(self, other)

    def __repr__(self):
        args = ", ".join(f"{i.value:g}" if i.op == "const" else i.name for i in self.inputs)
        return f"{self.name} = {self.op}({args}) {list(self.shape)}"


class Graph:
    def __init__(self):
        self.nodes = []

    def node(self, op, inputs=(), shape=(), name=None, value=None):
        inputs = tuple(i if isinstance(i, Node) else self.const(i) for i in inputs)
        n = Node(self, op, inputs, tuple(shape), name or f"t{len(self.nodes)}", value)
        self.nodes.append(n)
        return n

    def input(self, name, shape):
        if len(shape) > 2:
            raise ShapeError(f"{name}: rank {len(shape)}; the language stops at 2")
        return self.node("input", shape=shape, name=name)

    def const(self, value):
        return self.node("const", value=float(value))

    def add(self, a, b):
        a, b = (x if isinstance(x, Node) else self.const(x) for x in (a, b))
        return self.node("add", (a, b), broadcast(a.shape, b.shape))

    def mul(self, a, b):
        a, b = (x if isinstance(x, Node) else self.const(x) for x in (a, b))
        return self.node("mul", (a, b), broadcast(a.shape, b.shape))

    def exp(self, a):
        return self.node("exp", (a,), a.shape)

    def gelu(self, a):
        return self.node("gelu", (a,), a.shape)

    def sum(self, a):
        """The sum over the last axis."""
        if not a.shape:
            raise ShapeError(f"sum of {a.name}, a scalar")
        return self.node("sum", (a,), a.shape[:-1])

    def matmul(self, a, b):
        if len(a.shape) != 2 or len(b.shape) != 2 or a.shape[1] != b.shape[0]:
            raise ShapeError(f"matmul of {a.name} {a.shape} and {b.name} {b.shape}")
        return self.node("matmul", (a, b), (a.shape[0], b.shape[1]))

    @property
    def output(self):
        return self.nodes[-1]

    def users(self):
        users = {n: [] for n in self.nodes}
        for n in self.nodes:
            for i in n.inputs:
                users[i].append(n)
        return users

    def __repr__(self):
        return "\n".join(repr(n) for n in self.nodes if n.op != "const")
