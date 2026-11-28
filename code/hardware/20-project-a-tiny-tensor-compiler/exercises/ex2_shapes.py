"""Six graphs: which does the language accept, and with what shape? Predict, then run."""
import common  # noqa: F401
from tinycomp_graph import Graph, ShapeError

cases = {"(3, 1) + (1, 5)": lambda g: g.input("a", (3, 1)) + g.input("b", (1, 5)),
         "(3, 5) + (5,)": lambda g: g.input("a", (3, 5)) + g.input("b", (5,)),
         "(3, 5) + (3,)": lambda g: g.input("a", (3, 5)) + g.input("b", (3,)),
         "sum((3, 5)) + (5,)": lambda g: g.sum(g.input("a", (3, 5))) + g.input("b", (5,)),
         "sum((3, 5)) * (3, 1)": lambda g: g.sum(g.input("a", (3, 5))) * g.input("b", (3, 1)),
         "(3, 5) @ (5, 2) + (2,)": lambda g: g.matmul(g.input("a", (3, 5)),
                                                     g.input("w", (5, 2))) + g.input("b", (2,))}
for label, build in cases.items():
    try:
        print(f"{label:24s} -> {list(build(Graph()).shape)}")
    except ShapeError as error:
        print(f"{label:24s} rejected: {error}")
