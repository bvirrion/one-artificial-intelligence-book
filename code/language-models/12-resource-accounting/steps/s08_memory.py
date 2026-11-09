from collections import Counter

import torch
import torch.nn.functional as F
from lab.accounting import memory_bytes
from lab.base_model import BASE
from lab.gpt import GPT


def saved_tensors(model, x):
    """The distinct tensors autograd keeps for the backward pass, parameters excluded: shape and bytes; the loss."""
    weights = {p.untyped_storage().data_ptr() for p in model.parameters()}
    kept = {}

    def pack(t):
        storage = t.untyped_storage()
        if storage.data_ptr() not in weights:
            kept[storage.data_ptr()] = (tuple(t.shape), storage.nbytes())
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = F.cross_entropy(model(x).flatten(0, 1), x.flatten())
    return kept, loss


torch.manual_seed(0)
model, B, T = GPT(BASE), 8, 128
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
kept, loss = saved_tensors(model, torch.randint(BASE.vocab_size, (B, T)))
loss.backward()
opt.step()
weights, state = list(model.parameters()), [v for s in opt.state.values() for v in s.values() if v.dim() > 0]
measured = {"parameters": sum(p.nbytes for p in weights), "gradients": sum(p.grad.nbytes for p in weights),
            "optimiser": sum(v.nbytes for v in state), "activations": sum(n for _, n in kept.values())}
predicted = memory_bytes(BASE, B, T)
print(f"base, B={B}, T={T}       predicted     measured   (bytes)")
for name in [*measured, "total"]:
    print(f"{name:20s} {predicted[name]:12,} {measured.get(name, sum(measured.values())):12,}")
large = Counter(shape for shape, n in kept.values() if n >= 2**21)
print("largest kept:", ", ".join(f"{n} x {shape}" for shape, n in large.items()))
