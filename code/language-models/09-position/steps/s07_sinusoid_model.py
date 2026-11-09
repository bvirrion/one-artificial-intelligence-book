import torch
from lab.data import load_sample
from lab.gpt import GPT, GPTConfig
from lab.trainer import split, train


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


tok, tokens = load_sample()
cfg = GPTConfig(tok.vocab_size, d=64, heads=2, layers=1, block_size=32)
torch.manual_seed(1)
model = Sinusoid(cfg)
print(f"{sum(p.numel() for p in model.parameters())} parameters")
train(model, tokens, log_every=3000)
print(f"largest logit at the last position: {model(split(tokens)[1][:32][None])[0, -1].abs().max():.2f}")
print(f"largest change after the shuffle: {shuffle_test(model, tokens):.1e}")
