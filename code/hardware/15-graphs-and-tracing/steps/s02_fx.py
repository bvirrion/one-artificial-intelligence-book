"""torch.fx's symbolic trace of the block's feed-forward, node by node, with the Python code
fx generates from the graph; then of the whole block, which stops in the attention."""
import torch.fx
from graphs import block

model = block()
ff = torch.fx.symbolic_trace(model.feed_forward)
print("feed-forward:")
for node in ff.graph.nodes:
    print(f"  {node.op:12s} {node.name:8s} target {str(node.target):7s} args {node.args}")
print(ff.code.strip())
try:
    torch.fx.symbolic_trace(model)
except TypeError as error:
    print(f"whole block: TypeError: {error}")
