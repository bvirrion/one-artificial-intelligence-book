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


@torch.no_grad()
def shuffle_test(model, tokens):
    """Largest change of the last position's logits when the 31 tokens before it are shuffled."""
    _, val = split(tokens)
    x = val[:32][None]
    order = torch.randperm(31, generator=torch.Generator().manual_seed(0))
    shuffled = torch.cat([x[:, order], x[:, 31:]], dim=1)
    return (model(x)[0, -1] - model(shuffled)[0, -1]).abs().max().item()


tok, tokens = load_sample()
cfg = GPTConfig(tok.vocab_size, d=64, heads=2, layers=2, block_size=32)
torch.manual_seed(1)
model = NoPosition(cfg)
print(f"{sum(p.numel() for p in model.parameters())} parameters")
train(model, tokens, log_every=3000)
print(f"largest logit at the last position: {model(split(tokens)[1][:32][None])[0, -1].abs().max():.2f}")
print(f"largest change after the shuffle: {shuffle_test(model, tokens):.1e}")
