"""The fusion pass on four graphs: s01's, s02's chain of eight, a chain whose middle value
is read twice, and a row sum of an exponential. One group is one loop nest, one stored
result."""
from s01_language import gelu_bias
from s02_interpreter import chain8
from tinycomp_fuse import fuse, show
from tinycomp_graph import Graph

shared = Graph()
x = shared.input("x", (4, 8))
t = shared.exp(x * 2.0)                            # read twice below: stored, not fused
shared.gelu(t) + t
rowsum = Graph()
rowsum.sum(rowsum.exp(rowsum.input("x", (4, 8)) * 2.0))
for name, graph in (("gelu_bias", gelu_bias(4, 8)), ("chain8", chain8(4, 8)),
                    ("shared", shared), ("rowsum", rowsum)):
    groups = fuse(graph)
    ops = sum(len(group) for group in groups)
    print(f"{name}: {ops} operations in {len(groups)} group{'s' * (len(groups) > 1)}")
    print(show(groups))
