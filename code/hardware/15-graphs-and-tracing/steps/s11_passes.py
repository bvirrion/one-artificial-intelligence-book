"""Three compiler passes over an fx graph, written by hand: dead-code elimination, constant
folding and common-subexpression elimination. Each must leave the output unchanged."""
import torch
import torch.fx
from torch.fx.node import map_arg


class Scaled(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor([4.0, 9.0, 16.0]), requires_grad=False)

    def forward(self, x):
        w = self.scale.sqrt() * 2                # depends on no input: can be folded
        a = x * w
        b = x * w                                # the same computation again
        unused = x.exp()                         # noqa: F841  (computed, never used)
        return a + b


def dce(gm):
    """Remove every node that nothing uses, from the last to the first."""
    for node in reversed(list(gm.graph.nodes)):
        if node.op not in ("placeholder", "output") and not node.users:
            gm.graph.erase_node(node)
    return gm


def fold(gm):
    """Run every operation whose inputs are all constants, and keep its result as one."""
    value = {}
    for node in list(gm.graph.nodes):
        if node.op == "get_attr":
            value[node] = getattr(gm, node.target)
        elif node.op in ("call_function", "call_method") and node.all_input_nodes and all(
                n in value for n in node.all_input_nodes):
            args = map_arg(node.args, value.get)
            result = (node.target(*args) if node.op == "call_function"
                      else getattr(args[0], node.target)(*args[1:]))
            name = f"folded_{node.name}"
            gm.register_buffer(name, result)            # a constant of the module now
            with gm.graph.inserting_before(node):
                constant = gm.graph.get_attr(name)
            node.replace_all_uses_with(constant)
            gm.graph.erase_node(node)
            value[constant] = result
    return dce(gm)                                   # the inputs of a fold are now unused


def cse(gm):
    """Keep the first of operations with the same target and the same arguments."""
    first = {}
    for node in list(gm.graph.nodes):
        if node.op in ("get_attr", "call_function", "call_method"):
            key = (node.op, node.target, node.args, tuple(node.kwargs.items()))
            if key in first:
                node.replace_all_uses_with(first[key])
                gm.graph.erase_node(node)
            else:
                first[key] = node
    return gm


if __name__ == "__main__":
    x = torch.randn(3)
    gm = torch.fx.symbolic_trace(Scaled())
    expected = gm(x)
    print(f"traced     : {len(gm.graph.nodes)} nodes")
    for apply in (dce, fold, cse):
        gm = apply(gm)
        gm.recompile()
        print(f"after {apply.__name__:5s}: {len(gm.graph.nodes)} nodes,"
              f" output unchanged: {torch.equal(gm(x), expected)}")
    print(gm.code.strip())
