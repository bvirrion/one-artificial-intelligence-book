class Value:
    def __init__(self, data, parents=(), op=""):
        self.data = data
        self.parents = parents
        self.op = op

    def __repr__(self):
        return f"Value({self.data:g}, op={self.op!r})"

    def __add__(self, other):
        return Value(self.data + other.data, (self, other), "+")

    def __mul__(self, other):
        return Value(self.data * other.data, (self, other), "*")


a = Value(2.0)
b = Value(-3.0)
c = a * b
d = c + a
print(d, " made from", d.parents)
print(c, " made from", c.parents)
print(a, " made from", a.parents)
