"""fx with no leaf modules: a tracer that traces into every module, on the feed-forward and
on a layer norm, so that the operations inside appear as nodes."""
import common  # noqa: F401
import torch.fx
from graphs import block


class Inside(torch.fx.Tracer):
    def is_leaf_module(self, module, name):
        return False


model = block()
for name, module in (("feed-forward", model.feed_forward), ("layer norm", model.norm1)):
    for tracer in (torch.fx.Tracer(), Inside()):
        graph = tracer.trace(module)
        ops = [f"module {n.target}" if n.op == "call_module" else getattr(n.target, "__name__", n.target)
               for n in graph.nodes if n.op not in ("placeholder", "output", "get_attr")]
        print(f"{name:12s} {type(tracer).__name__:6s}: {ops}")
