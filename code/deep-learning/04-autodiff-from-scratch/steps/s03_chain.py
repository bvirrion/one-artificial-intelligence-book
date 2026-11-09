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
        return Value(self.data + other.data, (self, other), lambda g: (g, g), "+")

    def __mul__(self, other):
        a, b = self.data, other.data
        return Value(a * b, (self, other), lambda g: (g * b, g * a), "*")


def backward_along(nodes):
    nodes[0].grad = 1.0
    for node in nodes:
        for parent, part in zip(node.parents, node.vjp(node.grad), strict=True):
            parent.grad = parent.grad + part


x = Value(3.0)
u = x * Value(2.0)
v = u + Value(1.0)
y = v * Value(10.0)
backward_along([y, v, u])
print("y", y, " dy/dx", x.grad, " expected", 2 * 10.0)
