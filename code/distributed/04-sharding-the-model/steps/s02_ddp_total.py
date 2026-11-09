import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.gpt import GPT, GPTConfig
from lab.trainer import split

BATCH, BLOCK = 8, 64
tok, tokens = load_sample()
train_data, _ = split(tokens)
cfg = GPTConfig(tok.vocab_size, d=64, heads=2, layers=4, block_size=BLOCK)


def make_model():
    torch.manual_seed(1)
    return GPT(cfg)


def nbytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


class Saved:
    """Counts the bytes autograd keeps for the backward pass, once per storage, leaving out weights and buffers."""

    def __init__(self, model):
        self.seen = {t.untyped_storage().data_ptr() for t in [*model.parameters(), *model.buffers()]}
        self.bytes = 0

    def pack(self, t):
        key = t.untyped_storage().data_ptr()
        if key not in self.seen:
            self.seen.add(key)
            self.bytes += t.untyped_storage().nbytes()
        return t


def ledger(per_rank):
    """Bytes held by one process that trains on `per_rank` windows a step, with AdamW."""
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x, y = global_batch(train_data, torch.Generator().manual_seed(2), 1, per_rank, BLOCK, 0)
    saved = Saved(model)
    with torch.autograd.graph.saved_tensors_hooks(saved.pack, lambda t: t):
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    loss.backward()
    opt.step()
    state = [t for s in opt.state.values() for t in s.values()]
    return {"weights": nbytes(model.parameters()), "gradients": nbytes(p.grad for p in model.parameters()),
            "Adam state": nbytes(state), "activations": saved.bytes}


print(f"global batch of {BATCH} windows; every rank keeps the weights, their gradients and Adam's state")
print(f"{'world':>5} {'copies':>12} {'activations':>12} {'per rank':>12} {'all ranks':>12}")
for world in (1, 2, 4):
    held = ledger(BATCH // world)
    copies = held["weights"] + held["gradients"] + held["Adam state"]
    total = sum(held.values())
    print(f"{world:5} {copies:12,} {held['activations']:12,} {total:12,} {world * total:12,}")
