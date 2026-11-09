import torch
import torch.nn.functional as F
from lab.accounting import memory_bytes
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


held = ledger(BATCH)
formula = memory_bytes(cfg, BATCH, BLOCK)
print(f"{sum(p.numel() for p in make_model().parameters()):,} parameters, {BATCH} windows of {BLOCK} tokens")
print(f"{'':12} {'counted':>12} {'formula':>12}")
for (name, n), f in zip(held.items(), ("parameters", "gradients", "optimiser", "activations"), strict=True):
    print(f"{name:12} {n:12,} {formula[f]:12,}")
print(f"{'total':12} {sum(held.values()):12,} {formula['total']:12,}")
