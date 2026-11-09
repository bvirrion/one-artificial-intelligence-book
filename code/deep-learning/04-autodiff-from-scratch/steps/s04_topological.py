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


def topological_order(out):
    order, seen = [], set()

    def visit(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        for parent in node.parents:
            visit(parent)
        order.append(node)

    visit(out)
    return order


def backward(out):
    out.grad = 1.0
    for node in reversed(topological_order(out)):
        if node.vjp is not None:
            for parent, part in zip(node.parents, node.vjp(node.grad), strict=True):
                parent.grad = parent.grad + part


def depth_first_preorder(out):
    order, seen = [], set()

    def visit(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        order.append(node)
        for parent in node.parents:
            visit(parent)

    visit(out)
    return order


def build():
    x = Value(3.0)
    u = x * x
    return x, u + u * u


x, y = build()
backward(y)
print("y = x^2 + x^4 at 3:", y.data, " dy/dx", x.grad, " expected", 2 * 3 + 4 * 27)
print("order:", [n.op or "input" for n in topological_order(y)])

x, y = build()
y.grad = 1.0
for node in depth_first_preorder(y):
    if node.vjp is not None:
        for parent, part in zip(node.parents, node.vjp(node.grad), strict=True):
            parent.grad = parent.grad + part
print("in depth-first order instead: dy/dx", x.grad)
