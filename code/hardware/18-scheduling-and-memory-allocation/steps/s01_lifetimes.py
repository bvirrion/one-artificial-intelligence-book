"""A 4-block MLP traced with torch.fx: each tensor's bytes, the operation that writes it
(its birth) and the last operation that reads it, in the order the graph was traced."""
import torch
from liveness import Node, last_uses, live_bytes
from torch import fx, nn
from torch.fx.passes.shape_prop import ShapeProp


class Block(nn.Module):
    def __init__(self, d=256, ff=1024):
        super().__init__()
        self.up, self.down = nn.Linear(d, ff), nn.Linear(ff, d)

    def forward(self, x):
        return x + self.down(torch.nn.functional.gelu(self.up(x)))


def traced_graph(model, x):
    """The traced operations as Nodes, in fx's order; the graph's output is kept."""
    gm = fx.symbolic_trace(model)
    ShapeProp(gm).propagate(x)
    graph, keep = {}, ()
    for node in gm.graph.nodes:
        if node.op == "output":
            keep = (node.args[0].name,)
            continue
        meta = node.meta["tensor_meta"]
        nbytes = meta.shape.numel() * meta.dtype.itemsize
        graph[node.name] = Node(nbytes, tuple(a.name for a in node.all_input_nodes))
    return graph, keep


if __name__ == "__main__":
    model, x = nn.Sequential(*[Block() for _ in range(4)]), torch.randn(64, 256)
    graph, keep = traced_graph(model, x)
    order = tuple(graph)
    last, live = last_uses(graph, order, keep), live_bytes(graph, order, keep)
    print(f"{'tensor':12s} {'KiB':>5s} {'born':>5s} {'last read':>9s} {'live KiB':>9s}")
    for i, name in enumerate(order):
        end = "end" if last[name] == len(order) else last[name]
        print(f"{name:12s} {graph[name].nbytes // 1024:5d} {i:5d} {end!s:>9s} "
              f"{live[i] // 1024:9d}")
    total = sum(n.nbytes for n in graph.values())
    print(f"{len(order)} tensors, {total // 1024} KiB written; "
          f"peak live {max(live) // 1024} KiB")
