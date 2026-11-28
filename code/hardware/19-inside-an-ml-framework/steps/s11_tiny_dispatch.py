"""A dispatcher of our own over lab.micro's NumPy tensors: kernels registered by
(operator, key); a call's keys are its tensors' keys plus the included keys less the
excluded ones; the highest runs, and hands the call on with its own key excluded."""
import contextlib

import numpy as np
from lab.micro import Tensor, unbroadcast

ORDER = ("Logging", "Autograd", "CPU")                 # highest priority first
REGISTRY, INCLUDED, EXCLUDED, TRACE = {}, set(), set(), []


def register(op, key):
    def add(kernel):
        REGISTRY[op, key] = kernel
        return kernel
    return add


def dispatch(op, *args):
    keys = (set().union(*(a.keys for a in args)) | INCLUDED) - EXCLUDED
    key = next(k for k in ORDER if k in keys and (op, k) in REGISTRY)
    TRACE.append(f"{op}:{key}")
    return REGISTRY[op, key](op, *args)


@contextlib.contextmanager
def excluded(key):
    EXCLUDED.add(key)
    try:
        yield
    finally:
        EXCLUDED.discard(key)


def tensor(data, requires_grad=False):
    t = Tensor(data)
    t.keys = {"CPU", "Autograd"} if requires_grad else {"CPU"}
    return t


@register("add", "CPU")
def add_cpu(op, a, b):
    return tensor(a.data + b.data)


@register("mul", "CPU")
def mul_cpu(op, a, b):
    return tensor(a.data * b.data)


VJP = {"add": lambda a, b, g: (unbroadcast(g, a.shape), unbroadcast(g, b.shape)),
       "mul": lambda a, b, g: (unbroadcast(g * b.data, a.shape),
                               unbroadcast(g * a.data, b.shape))}


for op in VJP:
    @register(op, "Autograd")
    def autograd(op, a, b):
        with excluded("Autograd"):
            out = dispatch(op, a, b)                  # the kernels below compute the value
        out.parents, out.keys = (a, b), {"CPU", "Autograd"}
        out.vjp = lambda g: VJP[op](a, b, g)          # what lab.micro's backward() calls
        return out

    @register(op, "Logging")
    def logging(op, *args):
        print(f"  logging: {op} of shapes {[a.shape for a in args]}")
        with excluded("Logging"):
            return dispatch(op, *args)


if __name__ == "__main__":
    w, x = tensor(np.arange(3.0), requires_grad=True), tensor(np.ones(3))
    INCLUDED.add("Logging")
    z = dispatch("add", dispatch("mul", w, x), w)
    INCLUDED.discard("Logging")
    print("path: " + " -> ".join(TRACE))
    z.sum().backward()
    w2, x2 = Tensor(np.arange(3.0)), Tensor(np.ones(3))
    (w2 * x2 + w2).sum().backward()                       # lab.micro's own autograd
    print(f"z = {z.data}, dz/dw = {w.grad}; lab.micro alone: {w2.grad}")
