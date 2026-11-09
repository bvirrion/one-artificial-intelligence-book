"""Exercise 6: checkpoint every other block, and count what the backward pass keeps."""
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
torch.manual_seed(1)
model = GPT(cfg)
x, y = global_batch(train_data, torch.Generator().manual_seed(2), 1, BATCH, BLOCK, 0)


def saved_bytes(which):
    """Bytes saved for backward when the blocks in `which` run under checkpoint, once per storage."""
    seen = {t.untyped_storage().data_ptr() for t in [*model.parameters(), *model.buffers()]}
    total = 0

    def pack(t):
        nonlocal total
        if t.untyped_storage().data_ptr() not in seen:
            seen.add(t.untyped_storage().data_ptr())
            total += t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        h = model.token(x) + model.position(torch.arange(BLOCK))
        for i, block in enumerate(model.blocks):
            h = checkpoint(block, h, use_reentrant=False) if i in which else block(h)
        F.cross_entropy(model.head(model.norm(h)).flatten(0, 1), y.flatten())
    return total


for name, which in (("none", ()), ("blocks 0 and 2", (0, 2)), ("blocks 1 and 3", (1, 3)), ("all", (0, 1, 2, 3))):
    print(f"checkpointed {name:15}: {saved_bytes(which):12,} bytes saved, {len(which)} blocks run forward twice")
print(f"one block's input: {BATCH * BLOCK * cfg.d * 4:,} bytes")
