import time
from collections import defaultdict

import torch
from lab.base_model import base_model

model, tok = base_model()
ids = torch.tensor([tok.encode("The old house stood at the end of the lane. " * 6)[:64]])
spent = defaultdict(float)


def timed(module, name):
    """Hooks that add the module's own wall time to spent[name]."""
    def before(mod, args):
        mod.started = time.perf_counter()

    def after(mod, args, out):
        spent[name] += time.perf_counter() - mod.started

    module.register_forward_pre_hook(before)
    module.register_forward_hook(after)


timed(model.token, "token embedding")
timed(model.position, "position embedding")
for block in model.blocks:
    timed(block.norm1, "layer norms")
    timed(block.attention, "attention")
    timed(block.norm2, "layer norms")
    timed(block.feed_forward, "feed-forward")
timed(model.norm, "layer norms")
timed(model.head, "head")

calls = 50
with torch.no_grad():
    model(ids)
    spent.clear()
    start = time.perf_counter()
    for _ in range(calls):
        model(ids)
    total = (time.perf_counter() - start) / calls

print(f"one forward pass at T=64: {1000 * total:.2f} ms")
for name, seconds in sorted(spent.items(), key=lambda kv: -kv[1]):
    print(f"    {name:18s} {1000 * seconds / calls:6.3f} ms  {100 * seconds / calls / total:4.1f}%")
inside = sum(spent.values()) / calls
print(f"    {'outside the hooks':18s} {1000 * (total - inside):6.3f} ms  {100 * (total - inside) / total:4.1f}%")
