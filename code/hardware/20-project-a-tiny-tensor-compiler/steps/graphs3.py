"""The three graphs the chapter measures, a million elements each, with their inputs and the
NumPy expression a person would write for each."""
import numpy as np
from s01_language import gelu_bias
from s02_interpreter import chain8
from tinycomp_graph import Graph
from tinycomp_interp import C


def rowsum(rows, cols):
    g = Graph()
    g.sum(g.exp(g.input("x", (rows, cols)) * 2.0))
    return g


def numpy_gelu(a):
    return 0.5 * a * (1 + np.tanh(C * (a + 0.044715 * a * a * a)))


def three(n=1000, seed=0):
    """[(name, graph, inputs, the NumPy expression as a function of the inputs)]."""
    rng = np.random.default_rng(seed)
    x, y, b = rng.standard_normal((n, n)), rng.standard_normal((n, n)), rng.standard_normal(n)
    return [("gelu_bias", gelu_bias(n, n), {"x": x, "b": b}, lambda: numpy_gelu(x + b)),
            ("chain8", chain8(n, n), {"x": x, "y": y},
             lambda: np.exp(numpy_gelu(np.exp(x * 0.5 + 1.0) * 0.25 + y)) * y),
            ("rowsum", rowsum(n, n), {"x": x}, lambda: np.exp(x * 2.0).sum(axis=-1))]
