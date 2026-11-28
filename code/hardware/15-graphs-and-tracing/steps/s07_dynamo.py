"""Dynamo, torch.compile's front end, on five small functions: it reads Python's bytecode as
it runs and cuts a graph wherever it cannot follow. explain() counts the graphs, the breaks
and the operations, and gives each break's reason."""
import numpy as np
import torch
import torch._dynamo as dynamo
from graphs import WARNINGS


def clean(x):
    return (x * 2).relu().sum(-1)


def item(x):
    s = x.sum().item()                          # a Python float, out of any graph
    return x * s


def prints(x):
    y = x * 2
    print("  (prints: y computed)")
    return y + 1


def numpy_call(x):
    return x * 2 + torch.from_numpy(np.full(3, 3.0, dtype=np.float32))


def branch(x):
    if x.sum() > 0:
        return x * 2
    return x - 1


for f in (clean, item, prints, numpy_call, branch):
    dynamo.reset()
    e = dynamo.explain(f)(torch.randn(3))
    ops = sum(n.op not in ("placeholder", "output") for g in e.graphs for n in g.graph.nodes)
    print(f"{f.__name__:10s}: {e.graph_count} graphs, {e.graph_break_count} breaks,"
          f" {ops} operations")
    for b in e.break_reasons:
        print(f"    break: {str(b.reason).splitlines()[0][:70]}")
print(f"{len(WARNINGS)} warning kept, not printed: {WARNINGS[0].splitlines()[0][:60]}")
