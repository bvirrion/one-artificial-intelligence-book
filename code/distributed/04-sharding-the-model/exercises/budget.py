"""Weekend problem: the sharding budget of an invented 100-billion-parameter model, and a count of its formula."""
import math

import torch
from lab.gpt import Block, GPTConfig

# Part III: count what autograd saves for one block of our GPT, against the formula with dropout removed
s, b, h, a = 64, 8, 64, 2
block = Block(GPTConfig(vocab_size=512, d=h, heads=a, layers=1, block_size=s))
x = torch.randn(b, s, h, requires_grad=True)
seen, counted = {t.untyped_storage().data_ptr() for t in [*block.parameters(), *block.buffers()]}, 0


def pack(t):
    global counted
    if t.untyped_storage().data_ptr() not in seen:
        seen.add(t.untyped_storage().data_ptr())
        counted += t.untyped_storage().nbytes()
    return t


with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
    block(x)
values = 16 * s * b * h + a * s * s * b
stats = 2 * 2 * s * b  # each of the two norms keeps a mean and a reciprocal deviation per token
print(f"Part III: one block saves {counted:,} bytes; 4 x (16sbh + as^2b) = {4 * values:,}; "
      f"plus the norms' statistics {4 * stats:,}: {4 * (values + stats):,}")

# Parts I, II and IV: invented inputs, stated as such
L, h, a, s, b, M = 80, 10240, 80, 2048, 1, 80e9
psi = 12 * L * h * h
print(f"Part I: {psi:.4e} parameters; model state 16 psi = {16 * psi / 1e9:,.1f} GB")
for stage, fixed, sharded in ((1, 4, 12), (2, 2, 14), (3, 0, 16)):
    need = fixed * psi
    print(f"  stage {stage}: {fixed} psi kept whole = {need / 1e9:,.1f} GB, "
          f"{'never fits' if need >= M else f'P >= {math.ceil(sharded * psi / (M - need))}'}")
layer = s * b * h * (34 + 5 * a * s / h)
inputs = L * 2 * s * b * h
print(f"Part II: activations of one layer {layer / 1e9:.3f} GB, of all {L} layers {L * layer / 1e9:.1f} GB; "
      f"checkpointed, the layer inputs {inputs / 1e9:.3f} GB")
gathered = 2 * 12 * h * h
for name, extra in (("no checkpoint", L * layer + gathered), ("checkpointed", inputs + layer + 2 * gathered)):
    room = M - extra
    p = "never" if room <= 0 else f"P >= {math.ceil(16 * psi / room)}"
    print(f"  stage 3, {name}: {extra / 1e9:.2f} GB beside the model state, {p}")
for t in (2, 4, 8):
    per = s * b * h * (10 + 24 / t + 5 * a * s / (h * t))
    room = M - L * per - 2 * gathered / t
    print(f"Part IV: tensor parallel over {t}: one layer {per / 1e9:.3f} GB, all layers {L * per / 1e9:.1f} GB, "
          f"{'never' if room <= 0 else f'P >= {math.ceil(16 * psi / room)} devices in all'}")
