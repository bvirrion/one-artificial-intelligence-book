import math

import torch
from lab.data import load_sample
from lab.trainer import bigram_val_loss, train
from torch import nn


class CausalSelfAttention(nn.Module):
    def __init__(self, d, block_size):
        super().__init__()
        self.query = nn.Linear(d, d, bias=False)
        self.key = nn.Linear(d, d, bias=False)
        self.value = nn.Linear(d, d, bias=False)
        self.d = d
        one = torch.ones(block_size, block_size, dtype=torch.bool)
        self.register_buffer("future", torch.triu(one, diagonal=1))

    def forward(self, x):
        scores = self.query(x) @ self.key(x).transpose(1, 2) / self.d**0.5
        self.w = scores.softmax(dim=-1)
        return self.w @ self.value(x)


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d, block_size):
        super().__init__()
        self.token = nn.Embedding(vocab_size, d)
        self.position = nn.Embedding(block_size, d)
        self.attention = CausalSelfAttention(d, block_size)
        self.head = nn.Linear(d, vocab_size)

    def forward(self, ids):
        where = torch.arange(ids.shape[1], device=ids.device)
        return self.head(self.attention(self.token(ids) + self.position(where)))


tok, tokens = load_sample()
print(f"{len(tokens)} tokens, {tok.vocab_size} in the vocabulary")
torch.manual_seed(1)
model = TinyGPT(tok.vocab_size, d=64, block_size=32)
print(f"{sum(p.numel() for p in model.parameters())} parameters")
print(f"an untrained model should score {math.log(tok.vocab_size):.2f}")

print(f"the bigram baseline scores {bigram_val_loss(tokens, tok.vocab_size):.2f}")
train(model, tokens)

ids = torch.tensor([tok.encode("The light of the star bends as it passes")])
model(ids)
weights = model.attention.w[0]
for t, row in enumerate(weights.tolist()):
    best = max(range(len(row)), key=row.__getitem__)
    print(f"position {t:2d} {tok.token_text(ids[0, t].item())!r:10} looks at {best:2d}"
          f" with weight {row[best]:.2f}")
