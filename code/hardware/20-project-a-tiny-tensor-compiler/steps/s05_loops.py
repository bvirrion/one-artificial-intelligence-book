"""s04's groups lowered to the loop IR: s01's graph, a row sum, and a product with its
bias and GELU, where the product's own loop runs inside the store loop."""
from s01_language import gelu_bias
from tinycomp_fuse import fuse
from tinycomp_graph import Graph
from tinycomp_loops import lower, show

rowsum = Graph()
rowsum.sum(rowsum.exp(rowsum.input("x", (4, 8)) * 2.0))
linear = Graph()
a, w, b = linear.input("a", (4, 16)), linear.input("w", (16, 8)), linear.input("b", (8,))
linear.gelu(linear.matmul(a, w) + b)
for graph in (gelu_bias(4, 8), rowsum, linear):
    for group in fuse(graph):
        print(show(lower(group)))
