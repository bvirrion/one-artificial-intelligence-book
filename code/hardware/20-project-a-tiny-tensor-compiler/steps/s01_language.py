"""The graph of a bias add and a GELU, the end of a feed-forward layer's first product,
built in the tiny compiler's language: four lines of Python, three nodes."""
from tinycomp_graph import Graph


def gelu_bias(rows, cols):
    g = Graph()
    x, b = g.input("x", (rows, cols)), g.input("b", (cols,))
    g.gelu(x + b)
    return g


if __name__ == "__main__":
    print(gelu_bias(4, 8))
