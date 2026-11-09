import statistics
import time

import torch
import torch.nn.functional as F
from lab.data import load_sample
from lab.ddp import global_batch
from lab.gpt import GPT, GPTConfig
from lab.trainer import split
from torch.utils.checkpoint import checkpoint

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


def logits(model, ids, checkpointed):
    """GPT's forward pass written out, so that each block can run under checkpoint."""
    x = model.token(ids) + model.position(torch.arange(ids.shape[1]))
    for block in model.blocks:
        x = checkpoint(block, x, use_reentrant=False) if checkpointed else block(x)
    return model.head(model.norm(x))


def measure(checkpointed, repeats=21):
    """Bytes saved for backward, the gradients, and the median time of a forward and backward pass."""
    model = make_model()
    x, y = global_batch(train_data, torch.Generator().manual_seed(2), 1, BATCH, BLOCK, 0)
    saved = Saved(model)
    with torch.autograd.graph.saved_tensors_hooks(saved.pack, lambda t: t):
        loss = F.cross_entropy(logits(model, x, checkpointed).flatten(0, 1), y.flatten())
    loss.backward()
    grads = torch.cat([p.grad.reshape(-1) for p in model.parameters()])
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        F.cross_entropy(logits(model, x, checkpointed).flatten(0, 1), y.flatten()).backward()
        times.append(time.perf_counter() - start)
    return saved.bytes, grads, statistics.median(times)


plain, grads, t_plain = measure(False)
kept, grads_ck, t_ck = measure(True)
print(f"{BATCH} windows of {BLOCK} tokens, {cfg.layers} blocks; median of 21 forward and backward passes")
print(f"plain        : {plain:12,} bytes saved for backward, {t_plain * 1e3:5.1f} ms")
print(f"checkpointed : {kept:12,} bytes saved for backward, {t_ck * 1e3:5.1f} ms")
print(f"saved {kept / plain:.2f} as much, took {t_ck / t_plain:.2f} as long; "
      f"largest gradient difference {(grads - grads_ck).abs().max():.1e}")
