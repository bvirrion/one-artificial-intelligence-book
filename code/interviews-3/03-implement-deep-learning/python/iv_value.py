import math


class Value:
    """A scalar node: its value, its gradient, its parents and a function that
    pushes its gradient into theirs."""

    def __init__(self, data, parents=()):
        self.data, self.grad, self.parents = data, 0.0, parents
        self.push = lambda: None

    def __add__(self, other):
        out = Value(self.data + other.data, (self, other))
        out.push = lambda: (self._acc(out.grad), other._acc(out.grad))
        return out

    def __mul__(self, other):
        out = Value(self.data * other.data, (self, other))
        def push():
            self._acc(other.data * out.grad)
            other._acc(self.data * out.grad)

        out.push = push
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,))
        out.push = lambda: self._acc((1 - t * t) * out.grad)
        return out

    def _acc(self, g):
        self.grad += g  # += : a node used twice gets both contributions
