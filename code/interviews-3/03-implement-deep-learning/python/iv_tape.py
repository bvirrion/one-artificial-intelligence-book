import numpy as np

TAPE = []  # (output, [(input, vjp), ...]) in the order the operations ran


class Var:
    def __init__(self, value):
        self.value, self.grad = np.asarray(value, dtype=float), None


def record(value, *pairs):
    TAPE.append((out := Var(value), pairs))
    return out


def matmul(a, b):
    da, db = (a, lambda g: g @ b.value.T), (b, lambda g: a.value.T @ g)
    return record(a.value @ b.value, da, db)


def relu(a):
    return record(np.maximum(a.value, 0), (a, lambda g: g * (a.value > 0)))

def mean_square(a):
    return record((a.value**2).mean(), (a, lambda g: g * 2 * a.value / a.value.size))


def grad(loss, wrt):
    """Walk the tape backwards once: the tape is already a topological order."""
    for out, pairs in TAPE:  # leaves too: they are only ever inputs on the tape
        for v in (out, *(x for x, _ in pairs)):
            v.grad = None
    loss.grad = np.ones_like(loss.value)
    for out, pairs in reversed(TAPE):
        if out.grad is None:
            continue  # off the loss's path, a metric or another head: skip it
        for x, vjp in pairs:  # accumulate: x may feed several ops
            x.grad = vjp(out.grad) + (0.0 if x.grad is None else x.grad)
    TAPE.clear()  # one backward per tape, as frameworks free the graph
    return [x.grad for x in wrt]
