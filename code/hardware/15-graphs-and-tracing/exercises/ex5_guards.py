"""What makes dynamo compile again: a function compiled once with a counting backend, then
called with one thing changed at a time."""
import common  # noqa: F401
import torch
import torch._dynamo as dynamo
from graphs import WARNINGS  # noqa: F401  (dynamo's messages kept)

graphs = []


def counting(gm, example_inputs):
    graphs.append(gm)
    return gm.forward


def f(x, k, scale):
    return (x * scale).sum(-1) + k


changes = [("first call", torch.randn(4, 8), 1, 0.5),
           ("same again", torch.randn(4, 8), 1, 0.5),
           ("new values", torch.randn(4, 8) + 3, 1, 0.5),
           ("float64", torch.randn(4, 8, dtype=torch.float64), 1, 0.5),
           ("int k = 2", torch.randn(4, 8), 2, 0.5),
           ("int k = 3", torch.randn(4, 8), 3, 0.5),
           ("float scale = 0.7", torch.randn(4, 8), 3, 0.7),
           ("float scale = 0.9", torch.randn(4, 8), 3, 0.9),
           ("shape 4 x 16", torch.randn(4, 16), 3, 0.9),
           ("shape 4 x 32", torch.randn(4, 32), 3, 0.9),
           ("requires_grad", torch.randn(4, 32, requires_grad=True), 3, 0.9)]
dynamo.reset()
compiled = torch.compile(f, backend=counting)
for name, x, k, scale in changes:
    before = len(graphs)
    compiled(x, k, scale)
    print(f"{name:18s}: {'compiled a graph' if len(graphs) > before else 'reused a graph'}")
print(f"{len(graphs)} graphs")
