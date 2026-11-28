import math


class Dual:
    """a + b eps with eps^2 = 0: carrying b through f computes f'(x) b exactly."""

    def __init__(self, val, tan=0.0):
        self.val, self.tan = val, tan

    def __add__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(self.val + o.val, self.tan + o.tan)

    def __mul__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(self.val * o.val, self.tan * o.val + self.val * o.tan)

    def __truediv__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(self.val / o.val, (self.tan * o.val - self.val * o.tan) / o.val**2)

    __radd__, __rmul__ = __add__, __mul__


def sin(x):
    return Dual(math.sin(x.val), math.cos(x.val) * x.tan)


def exp(x):
    e = math.exp(x.val)
    return Dual(e, e * x.tan)


def jvp(f, x, v):
    """f(x) and the directional derivative J(x) v, in one forward pass."""
    out = f([Dual(a, b) for a, b in zip(x, v, strict=True)])
    return [o.val for o in out], [o.tan for o in out]
