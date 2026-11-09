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


a = Value(2.0)
b = Value(-3.0)
c = a * b
print("what c sends back if its own gradient is 1:", c.vjp(1.0))
print("what c sends back if its own gradient is 5:", c.vjp(5.0))
d = c + a
print("what d sends back if its own gradient is 1:", d.vjp(1.0))
