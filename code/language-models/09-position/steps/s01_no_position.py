import torch
from lab.data import load_sample
from lab.gpt import GPT, GPTConfig
from lab.trainer import train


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


tok, tokens = load_sample()
cfg = GPTConfig(tok.vocab_size, d=64, heads=2, layers=1, block_size=32)
torch.manual_seed(1)
model = NoPosition(cfg)
print(f"{sum(p.numel() for p in model.parameters())} parameters")
train(model, tokens, log_every=3000)
