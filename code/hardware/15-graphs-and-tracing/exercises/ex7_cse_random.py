"""s11's CSE on a function that draws two random tensors: the two draws look like the same
operation on the same input, and CSE merges them. fx's purity test knows better."""
import common  # noqa: F401
import torch
import torch.fx
from s11_passes import cse


def noise(x):
    return torch.rand_like(x) - torch.rand_like(x)  # the difference of two draws


torch.manual_seed(0)
x = torch.zeros(100_000)
for name in ("as traced", "after s11's cse"):
    gm = torch.fx.symbolic_trace(noise)
    if name != "as traced":
        cse(gm)
        gm.recompile()
    y = gm(x)
    print(f"{name:16s}: {len(gm.graph.nodes)} nodes, std of the output {y.std():.4f}")
draws = [n for n in torch.fx.symbolic_trace(noise).graph.nodes if n.op == "call_function"][:2]
print("fx's is_impure on the draws:", [n.is_impure() for n in draws])
