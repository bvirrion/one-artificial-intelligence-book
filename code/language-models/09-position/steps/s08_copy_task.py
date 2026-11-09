import math

import torch
import torch.nn.functional as F
from lab.gpt import GPT, GPTConfig
from lab.trainer import split


class NoPosition(GPT):
    """The lab's GPT with its position embedding deleted."""

    def __init__(self, cfg):
        super().__init__(cfg)
        del self.position

    def features(self, ids):
        x = self.token(ids)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


def sinusoids(T, d):
    """PE(p, 2i) = sin(p / 10000^(2i/d)) and PE(p, 2i + 1) = cos(p / 10000^(2i/d))."""
    angle = torch.arange(T)[:, None] / 10000 ** (torch.arange(0, d, 2) / d)
    table = torch.zeros(T, d)
    table[:, 0::2], table[:, 1::2] = angle.sin(), angle.cos()
    return table


class Sinusoid(NoPosition):
    """A fixed table of sinusoids in place of the learned embedding: a buffer, not a parameter."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.register_buffer("table", sinusoids(cfg.block_size, cfg.d), persistent=False)

    def features(self, ids):
        x = self.token(ids) + self.table[: ids.shape[1]]
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


@torch.no_grad()
def shuffle_test(model, tokens):
    """Largest change of the last position's logits when the 31 tokens before it are shuffled."""
    _, val = split(tokens)
    x = val[:32][None]
    order = torch.randperm(31, generator=torch.Generator().manual_seed(0))
    shuffled = torch.cat([x[:, order], x[:, 31:]], dim=1)
    return (model(x)[0, -1] - model(shuffled)[0, -1]).abs().max().item()


def copy_loss(model, g, k=3, batch_size=32, vocab=16):
    """Random tokens; the target at position t is the token k places back."""
    x = torch.randint(vocab, (batch_size, 32), generator=g)
    logits = model(x)[:, k:]
    return F.cross_entropy(logits.reshape(-1, vocab), x[:, :-k].reshape(-1))


def copy_task(model, steps=1000, seed=1):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(steps):
        loss = copy_loss(model, g)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return copy_loss(model, torch.Generator().manual_seed(1234), batch_size=256).item()


cfg = GPTConfig(16, d=64, heads=2, layers=1, block_size=32)
print(f"chance: {math.log(16):.3f}")
for name, kind in (("none", NoPosition), ("learned", GPT), ("sinusoid", Sinusoid)):
    torch.manual_seed(1)
    print(f"{name:9} {copy_task(kind(cfg)):.3f}")
