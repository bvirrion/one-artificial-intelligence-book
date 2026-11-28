"""Differential testing: 500 random graphs of broadcasts, elementwise chains, sums and
products, each compiled and compared with the interpreter. All 500 kernels go in one C++
file, compiled once. Then the same graphs with s08's wrapped indexing."""
import numpy as np
from s08_broadcast_bug import wrapped
from tinycomp_c import HEADER, Compiled, compile_c, kernels_of, source_of
from tinycomp_graph import Graph, ShapeError
from tinycomp_interp import interpret
from tinycomp_loops import index


def random_graph(rng):
    g, (R, C) = Graph(), (int(v) for v in rng.integers(1, 6, 2))
    nodes = [g.input("x0", (R, C))]
    for i, shape in enumerate([(C,), (R, 1), (1, C), (R, C)][: rng.integers(1, 4)]):
        nodes.append(g.input(f"x{i + 1}", shape))
    if rng.random() < 0.25:                        # a product to start from
        K = int(rng.integers(1, 6))
        nodes.append(g.matmul(g.input("a", (R, K)), g.input("w", (K, C))))
    for _ in range(rng.integers(2, 8)):
        op = rng.choice(["add", "mul", "mul", "exp", "gelu"])
        a = nodes[rng.integers(len(nodes))]
        if op in ("exp", "gelu"):
            nodes.append(getattr(g, op)(a * 0.5 if op == "exp" else a))
            continue
        try:
            nodes.append(getattr(g, op)(a, nodes[rng.integers(len(nodes))]))
        except ShapeError:
            continue
    if rng.random() < 0.3 and g.output.shape:
        g.sum(g.output)
    return g


def check(graphs, indexer):
    """Compiles every graph in one library; returns the indices of those that disagree."""
    kernels = [kernels_of(g, indexer) for g in graphs]
    lib = compile_c(HEADER + "".join(source_of(k, prefix=f"g{n}_", header="")
                                     for n, k in enumerate(kernels)))
    rng, bad = np.random.default_rng(1), []
    for n, (g, k) in enumerate(zip(graphs, kernels, strict=True)):
        inputs = {v.name: rng.standard_normal(v.shape) for v in g.nodes if v.op == "input"}
        out, (ref, _) = Compiled(g, lib, k, prefix=f"g{n}_")(inputs), interpret(g, inputs)
        if not np.allclose(out, ref, rtol=1e-12, atol=1e-12):
            bad.append(n)
    return bad, sum(len(k) for k in kernels)


def live(g):
    """The nodes the output depends on; the others are computed and never read."""
    seen, todo = set(), [g.output]
    while todo:
        n = todo.pop()
        if n not in seen:
            seen.add(n)
            todo.extend(n.inputs)
    return seen


def reads_column(g, nodes):
    """Does one of nodes read an (R, 1) operand, R > 1, across C > 1 columns?"""
    return any(len(u.shape) == 2 and u.shape[0] > 1 and u.shape[1] == 1 and v.shape[-1] > 1
               for v in nodes if v.op in ("add", "mul") for u in v.inputs)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    graphs = [random_graph(rng) for _ in range(500)]
    columns = [n for n, g in enumerate(graphs) if reads_column(g, g.nodes)]
    used = [n for n, g in enumerate(graphs) if reads_column(g, live(g))]
    print(f"500 random graphs, {sum(len(g.nodes) for g in graphs)} nodes")
    print(f"{len(columns)} broadcast a column across rows, "
          f"{len(used)} on the way to the output")
    for name, indexer in (("correct indexing", index), ("wrapped indexing", wrapped)):
        bad, kernels = check(graphs, indexer)
        print(f"{name}: {kernels} kernels, {len(bad)} graphs disagree"
              + (f", the first is graph {bad[0]}:" if bad else ""))
    print(graphs[bad[0]])
