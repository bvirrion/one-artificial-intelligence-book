"""Shapes inferred as each node is built: three broadcasts the language accepts, and four
graphs it rejects with a message, before anything runs."""
from tinycomp_graph import Graph, ShapeError

g = Graph()
x, b, col, row = (g.input("x", (4, 8)), g.input("b", (8,)), g.input("col", (4, 1)),
                  g.input("row", (1, 8)))
for node in (x + b, x * col, row + col, g.sum(x), g.sum(g.sum(x))):
    print(f"{node.op}({', '.join(i.name for i in node.inputs)}) -> {list(node.shape)}")
bad = {"x + a vector of 4": lambda: x + g.input("v", (4,)),
       "x @ x": lambda: g.matmul(x, x),
       "a rank-3 input": lambda: g.input("cube", (2, 4, 8)),
       "the sum of a scalar": lambda: g.sum(g.sum(g.sum(x)))}
for label, build in bad.items():
    try:
        build()
    except ShapeError as error:
        print(f"rejected, {label}: {error}")
