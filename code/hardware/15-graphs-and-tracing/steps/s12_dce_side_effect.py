"""s11's dead-code elimination on a function whose first line works in
place: nothing uses its result, so the pass removes it, and the output changes.
fx's own pass removes it too; told that a method ending in _ has an effect, it
keeps it."""
import torch
import torch.fx
from s11_passes import dce


def bump(x):
    x.add_(1)                                    # changes x; its result is not used
    return x * 2


def in_place(node):
    in_place_method = node.op == "call_method" and node.target.endswith("_")
    return node.is_impure() or in_place_method


x = torch.tensor([1.0, 2.0])
print("eager             :", bump(x.clone()))
for name in ("s11's dce", "fx's own", "fx's, in_place"):
    gm = torch.fx.symbolic_trace(bump)
    if name == "s11's dce":
        dce(gm)
    else:
        gm.graph.eliminate_dead_code(in_place if name == "fx's, in_place" else None)
    gm.recompile()
    print(f"{name:18s}:", gm(x.clone()), " nodes:", [n.name for n in gm.graph.nodes])
