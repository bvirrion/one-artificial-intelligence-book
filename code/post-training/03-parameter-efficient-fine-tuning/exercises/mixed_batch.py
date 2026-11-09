"""Exercise 8: one batch, two customers, two adapters, one forward pass, without merging anything."""
import torch
from lab.base_model import base_model
from lab.chat import SPECIALS
from lab.lora import LoRALinear, adapters, add_lora
from lab.sft import collate, example
from lab.tasks import make_tasks
from torch import nn


class MultiLoRA(nn.Module):
    """A frozen layer with several adapters; row b of the batch uses adapter which[b]."""

    def __init__(self, lora: LoRALinear, states: list):
        super().__init__()
        self.linear, self.scale, self.which = lora.linear, lora.scale, None
        self.A = torch.stack([a for a, _ in states])  # adapters x r x in
        self.B = torch.stack([b for _, b in states])  # adapters x out x r

    def forward(self, x):
        A, B = self.A[self.which], self.B[self.which]
        return self.linear(x) + self.scale * torch.einsum("bti,bri->btr", x, A) @ B.transpose(1, 2)


torch.set_num_threads(1)
model, tok = base_model("small")
add_lora(model, r=4, alpha=8.0)
layers = adapters(model)
g = torch.Generator().manual_seed(2)
states = [[(m.A.detach().clone(), 0.1 * torch.randn(m.B.shape, generator=g)) for m in layers] for _ in range(2)]
x, _ = collate([example(tok, t) for t in make_tasks(8, seed=1)], SPECIALS["pad"])
which = torch.tensor([0, 1, 0, 1, 1, 0, 0, 1])

with torch.no_grad():
    alone = []
    for state in states:  # each adapter on the whole batch, the slow way
        for m, (a, b) in zip(layers, state, strict=True):
            m.A.copy_(a)
            m.B.copy_(b)
        alone.append(model(x))
    expected = torch.where(which[:, None, None] == 0, alone[0], alone[1])
    for block in model.blocks:
        for name in ("query", "key", "value", "out"):
            lora = getattr(block.attention, name)
            i = layers.index(lora)
            multi = MultiLoRA(lora, [state[i] for state in states])
            multi.which = which
            setattr(block.attention, name, multi)
    mixed = model(x)
print(f"rows per adapter: {int((which == 0).sum())} and {int((which == 1).sum())}")
print(f"largest difference, mixed batch against each adapter alone: {(mixed - expected).abs().max().item():.2e}")
print(f"the two adapters differ by up to {(alone[0] - alone[1]).abs().max().item():.2f} in the logits")
